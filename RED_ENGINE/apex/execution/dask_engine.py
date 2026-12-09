from time import perf_counter
import os
import time

from dask.distributed import Client, LocalCluster, as_completed, get_task_stream

from .scheduler import build_engine_tasks, partition_static


def _execute_task(task, delay_seconds=0.0):
    import os
    import time
    from time import perf_counter

    from apex.core.monte_carlo import simulate_chunk

    if delay_seconds:
        time.sleep(delay_seconds)
    wall_started = time.time()
    started = perf_counter()
    result = simulate_chunk(*task)
    result["worker_id"] = f"DASK-PID-{os.getpid()}"
    result["task_seconds"] = perf_counter() - started
    result["started_wall"] = wall_started
    result["completed_wall"] = time.time()
    result["status"] = "completed"
    result["attempts"] = 1
    return result


def _terminate_worker():
    os._exit(17)


def _active_workers(client):
    return set(client.scheduler_info()["workers"])


def _wait_for_processing(client, worker, task_key, timeout=15.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        processing = client.processing()
        if task_key in processing.get(worker, []):
            return
        time.sleep(0.02)
    raise RuntimeError(
        f"Dask did not start fault-injection task {task_key} on worker {worker}."
    )


def _inject_worker_failure(client, worker, task_key, fault_events):
    _wait_for_processing(client, worker, task_key)
    fault_events.append({
        "event": "fault_task_started",
        "worker": worker,
        "task": task_key,
        "timestamp": time.time(),
    })
    time.sleep(0.1)

    try:
        client.run(_terminate_worker, workers=[worker])
    except Exception as exc:
        # A connection error is expected when the worker process exits.
        fault_events.append({
            "event": "worker_termination_request_returned",
            "worker": worker,
            "detail": f"{type(exc).__name__}: {exc}",
            "timestamp": time.time(),
        })

    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline:
        if worker not in _active_workers(client):
            fault_events.append({
                "event": "worker_failure_detected",
                "worker": worker,
                "timestamp": time.time(),
            })
            return
        time.sleep(0.02)
    raise RuntimeError(f"Dask did not detect the failed worker {worker}.")


def _event_key(event):
    key = event.get("key")
    if key is not None:
        return str(key)
    return str(event.get("task", ""))


def run_dask(config, assets, cholesky, workers, scheduling="Dynamic",
             inject_failure=False, progress_callback=None,
             cancellation_event=None):
    if workers < 1:
        raise ValueError("Worker count must be positive.")
    if cancellation_event is not None and cancellation_event.is_set():
        raise RuntimeError("Experiment cancelled.")

    tasks = build_engine_tasks(config, assets, cholesky)
    if inject_failure and workers < 2:
        raise ValueError("Fault-tolerance demonstration requires at least two workers.")

    started = perf_counter()
    cluster = LocalCluster(
        n_workers=workers,
        threads_per_worker=1,
        processes=True,
        dashboard_address=None,
        death_timeout=30,
    )
    client = Client(cluster)
    fault_events = []
    dask_events = []
    results = []
    try:
        client.get_task_stream()
        worker_addresses = list(client.scheduler_info()["workers"])
        futures = []
        fault_future = None
        fault_worker = None
        fault_key = None

        with get_task_stream(client=client) as task_stream:
            if scheduling.lower() == "static":
                batches = partition_static(tasks, max(1, len(worker_addresses)))
                assignments = []
                for worker_index, batch in enumerate(batches):
                    for task in batch:
                        assignments.append(
                            (task, worker_addresses[worker_index])
                        )
                if inject_failure:
                    fault_worker = assignments[-1][1]
                    fault_task = assignments[-1][0]
                    fault_key = f"red-engine-{fault_task[0]}"
                for task, address in assignments:
                    key = f"red-engine-{task[0]}"
                    is_fault_task = key == fault_key
                    future = client.submit(
                        _execute_task,
                        task,
                        2.0 if is_fault_task else 0.0,
                        key=key,
                        workers=[address],
                        allow_other_workers=bool(inject_failure),
                        pure=False,
                        retries=2,
                    )
                    futures.append(future)
                    if is_fault_task:
                        fault_future = future
            else:
                if inject_failure:
                    fault_worker = worker_addresses[-1]
                    fault_task = tasks[0]
                    fault_key = f"red-engine-{fault_task[0]}"
                    fault_future = client.submit(
                        _execute_task,
                        fault_task,
                        2.0,
                        key=fault_key,
                        workers=[fault_worker],
                        allow_other_workers=True,
                        pure=False,
                        retries=2,
                    )
                    futures.append(fault_future)
                    tasks_to_submit = tasks[1:]
                else:
                    tasks_to_submit = tasks
                for task in tasks_to_submit:
                    key = f"red-engine-{task[0]}"
                    futures.append(
                        client.submit(
                            _execute_task,
                            task,
                            key=key,
                            pure=False,
                            retries=2,
                        )
                    )

            if inject_failure:
                fault_events.append({
                    "event": "worker_failure_requested",
                    "worker": fault_worker,
                    "task": fault_key,
                    "timestamp": time.time(),
                })
                _inject_worker_failure(
                    client,
                    fault_worker,
                    fault_key,
                    fault_events,
                )

            for future, result in as_completed(futures, with_results=True):
                if cancellation_event is not None and cancellation_event.is_set():
                    client.cancel(futures)
                    raise RuntimeError("Experiment cancelled.")
                if future is fault_future:
                    result["attempts"] = 2
                    result["status"] = "recovered"
                    fault_events.append({
                        "event": "task_recovery_verified",
                        "worker": result["worker_id"],
                        "task": fault_key,
                        "chunk_id": int(result["chunk_id"]),
                        "timestamp": time.time(),
                    })
                results.append(result)
                if progress_callback:
                    progress_callback(len(results), len(tasks))
        dask_events = list(task_stream.data)

        if cancellation_event is not None and cancellation_event.is_set():
            client.cancel(futures)
            raise RuntimeError("Experiment cancelled.")
    finally:
        client.close()
        cluster.close()

    elapsed = perf_counter() - started
    unique_results = {}
    for result in results:
        unique_results[int(result["chunk_id"])] = result
    results = [unique_results[chunk_id] for chunk_id in sorted(unique_results)]
    expected_chunk_ids = set(range(len(tasks)))
    if set(unique_results) != expected_chunk_ids:
        missing_ids = sorted(expected_chunk_ids - set(unique_results))[:10]
        unexpected_ids = sorted(set(unique_results) - expected_chunk_ids)[:10]
        raise RuntimeError(
            f"Dask chunk IDs mismatch; missing={missing_ids}, "
            f"unexpected={unexpected_ids}."
        )
    if sum(result["count"] for result in results) != config.simulations:
        raise RuntimeError("Dask result aggregation lost or duplicated simulations.")

    if inject_failure:
        fault_events.append({
            "event": "recovery_completed",
            "unique_chunks": len(results),
            "expected_chunks": len(tasks),
            "timestamp": time.time(),
        })
        results[0]["fault_events"] = fault_events
    if results and dask_events:
        results[0]["dask_task_stream"] = dask_events

    import numpy as np

    returns = np.concatenate([result["returns"] for result in results])
    values = np.concatenate([result["terminal_values"] for result in results])
    return returns, values, results, elapsed
