from concurrent.futures import ProcessPoolExecutor, as_completed
from time import perf_counter
import os
import threading
import numpy as np
from red_engine.core.random_streams import chunk_ranges
from red_engine.core.simulation import simulate_chunk


def _task(args):
    started = perf_counter()
    result = simulate_chunk(*args)
    result['worker_id'] = f'PID-{os.getpid()}'
    result['task_seconds'] = perf_counter() - started
    return result


def _static_batch(batch):
    return [_task(task) for task in batch]


def build_tasks(config, assets, cholesky):
    weights = np.array([a.weight for a in assets], dtype=np.float64)
    means = np.array([a.annual_return for a in assets], dtype=np.float64)
    vols = np.array([a.annual_volatility for a in assets], dtype=np.float64)
    tasks = []
    for chunk_id, (start, end) in enumerate(chunk_ranges(config.simulations, config.chunk_size)):
        tasks.append((chunk_id, end-start, config.master_seed, config.initial_value,
                      config.horizon_years, weights, means, vols, cholesky))
    return tasks


def _collect(results):
    results = sorted(results, key=lambda x: x['chunk_id'])
    returns = np.concatenate([r['returns'] for r in results])
    values = np.concatenate([r['terminal_values'] for r in results])
    return returns, values, results


def _partition_static(tasks, workers):
    # Round-robin assignment is fixed before execution begins.
    return [tasks[i::workers] for i in range(workers) if tasks[i::workers]]


def run_sequential(config, assets, cholesky, scheduling='Dynamic'):
    tasks = build_tasks(config, assets, cholesky)
    start = perf_counter()
    results = [_task(t) for t in tasks]
    elapsed = perf_counter() - start
    returns, values, chunks = _collect(results)
    return returns, values, chunks, elapsed


def run_multiprocessing(config, assets, cholesky, workers, scheduling='Dynamic'):
    tasks = build_tasks(config, assets, cholesky)
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        if scheduling == 'Static':
            batches = _partition_static(tasks, workers)
            nested = list(pool.map(_static_batch, batches))
            results = [item for batch in nested for item in batch]
        else:
            futures = [pool.submit(_task, task) for task in tasks]
            results = [future.result() for future in as_completed(futures)]
    elapsed = perf_counter() - start
    returns, values, chunks = _collect(results)
    return returns, values, chunks, elapsed


def run_dask(config, assets, cholesky, workers, scheduling='Dynamic', inject_failure=False):
    try:
        from dask.distributed import Client, LocalCluster, as_completed as dask_as_completed
    except ImportError as exc:
        raise RuntimeError('Dask is not installed. Install requirements.txt.') from exc
    tasks = build_tasks(config, assets, cholesky)
    start = perf_counter()
    cluster = LocalCluster(n_workers=workers, threads_per_worker=1,
                           processes=True, dashboard_address=None,
                           death_timeout=30)
    client = Client(cluster)
    try:
        # Dask's default work stealing and task dispatch provide dynamic scheduling.
        # Static mode submits fixed worker batches to the scheduler up front.
        if scheduling == 'Static':
            worker_addresses = list(client.scheduler_info()['workers'])
            batches = _partition_static(tasks, max(1, len(worker_addresses)))
            futures = [client.submit(_static_batch, batch, workers=[worker_addresses[i]],
                                     allow_other_workers=False, pure=False, retries=2)
                       for i, batch in enumerate(batches)]
            nested = client.gather(futures)
            results = [item for batch in nested for item in batch]
        else:
            futures = [client.submit(_task, task, pure=False, retries=2) for task in tasks]
            if inject_failure:
                worker_addresses = list(client.scheduler_info()['workers'])
                if len(worker_addresses) > 1:
                    target = worker_addresses[-1]
                    def terminate_worker():
                        def _exit_worker():
                            os._exit(17)
                        try:
                            client.run(_exit_worker, workers=[target])
                        except Exception:
                            pass
                    threading.Timer(0.20, terminate_worker).start()
            results = []
            for future in dask_as_completed(futures, with_results=True):
                _, result = future
                results.append(result)
    finally:
        client.close()
        cluster.close()
    elapsed = perf_counter() - start
    returns, values, chunks = _collect(results)
    return returns, values, chunks, elapsed
