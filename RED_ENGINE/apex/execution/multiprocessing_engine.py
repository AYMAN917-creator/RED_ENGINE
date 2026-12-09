from concurrent.futures import ProcessPoolExecutor, as_completed
from time import perf_counter
import os
import time

from apex.core.monte_carlo import simulate_chunk
from .scheduler import build_engine_tasks, partition_static


def _execute_task(task):
    from time import perf_counter
    started = perf_counter()
    wall_started = time.time()
    result = simulate_chunk(*task)
    result["worker_id"] = f"PID-{os.getpid()}"
    result["task_seconds"] = perf_counter() - started
    result["started_wall"] = wall_started
    result["completed_wall"] = time.time()
    result["status"] = "completed"
    result["attempt"] = 1
    return result


def _execute_static_batch(batch):
    return [_execute_task(task) for task in batch]


def run_multiprocessing(config, assets, cholesky, workers, scheduling="Dynamic",
                        progress_callback=None, cancellation_event=None):
    if workers < 1:
        raise ValueError("Worker count must be positive.")
    if cancellation_event is not None and cancellation_event.is_set():
        raise RuntimeError("Experiment cancelled.")
    tasks = build_engine_tasks(config, assets, cholesky)
    started = perf_counter()

    with ProcessPoolExecutor(max_workers=workers) as pool:
        if scheduling.lower() == "static":
            batches = partition_static(tasks, workers)
            futures = [
                pool.submit(_execute_static_batch, batch)
                for batch in batches
            ]
            results = []
            for future in as_completed(futures):
                if cancellation_event is not None and cancellation_event.is_set():
                    for pending in futures:
                        pending.cancel()
                    pool.shutdown(wait=True, cancel_futures=True)
                    raise RuntimeError("Experiment cancelled.")
                results.extend(future.result())
                if progress_callback:
                    progress_callback(len(results), len(tasks))
        else:
            futures = [pool.submit(_execute_task, task) for task in tasks]
            results = []
            for future in as_completed(futures):
                if cancellation_event is not None and cancellation_event.is_set():
                    for pending in futures:
                        pending.cancel()
                    pool.shutdown(wait=True, cancel_futures=True)
                    raise RuntimeError("Experiment cancelled.")
                results.append(future.result())
                if progress_callback:
                    progress_callback(len(results), len(tasks))

    elapsed = perf_counter() - started
    results.sort(key=lambda result: result["chunk_id"])

    import numpy as np
    returns = np.concatenate([result["returns"] for result in results])
    values = np.concatenate([result["terminal_values"] for result in results])
    return returns, values, results, elapsed
