from time import perf_counter
import os
import time

from apex.core.monte_carlo import simulate_chunk
from .scheduler import build_engine_tasks


def run_sequential(config, assets, cholesky, progress_callback=None,
                   cancellation_event=None):
    tasks = build_engine_tasks(config, assets, cholesky)
    start = perf_counter()
    results = []
    for task in tasks:
        if cancellation_event is not None and cancellation_event.is_set():
            raise RuntimeError("Experiment cancelled.")
        task_start = perf_counter()
        wall_started = time.time()
        result = simulate_chunk(*task)
        result["worker_id"] = f"PID-{os.getpid()}"
        result["task_seconds"] = perf_counter() - task_start
        result["started_wall"] = wall_started
        result["completed_wall"] = time.time()
        result["status"] = "completed"
        result["attempt"] = 1
        results.append(result)
        if progress_callback:
            progress_callback(len(results), len(tasks))
    elapsed = perf_counter() - start

    results.sort(key=lambda result: result["chunk_id"])
    import numpy as np
    returns = np.concatenate([result["returns"] for result in results])
    values = np.concatenate([result["terminal_values"] for result in results])
    return returns, values, results, elapsed
