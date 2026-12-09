import numpy as np


def speedup_and_efficiency(sequential_seconds, worker_seconds, workers):
    sequential_seconds = float(sequential_seconds)
    worker_seconds = np.asarray(worker_seconds, dtype=np.float64)
    workers = np.asarray(workers, dtype=np.float64)
    if sequential_seconds <= 0:
        raise ValueError("Sequential reference time must be positive.")
    if np.any(worker_seconds <= 0) or np.any(workers <= 0):
        raise ValueError("Worker measurements must be positive.")
    speedup = sequential_seconds / worker_seconds
    efficiency = speedup / workers
    return speedup, efficiency


def statistical_convergence(reference, smaller):
    reference = np.asarray(reference, dtype=np.float64)
    smaller = np.asarray(smaller, dtype=np.float64)
    if reference.size == 0 or smaller.size == 0:
        raise ValueError("Statistical accuracy arrays cannot be empty.")
    return {
        "reference_mean": float(reference.mean()),
        "comparison_mean": float(smaller.mean()),
        "absolute_mean_difference": float(abs(reference.mean() - smaller.mean())),
        "relative_mean_difference": float(
            abs(reference.mean() - smaller.mean()) / max(abs(reference.mean()), 1e-12)
        ),
        "reference_std": float(reference.std()),
        "comparison_std": float(smaller.std()),
    }
