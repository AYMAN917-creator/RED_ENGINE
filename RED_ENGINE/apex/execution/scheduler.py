from dataclasses import dataclass

import numpy as np

from apex.core.random_generator import chunk_ranges


@dataclass(frozen=True)
class TaskSpec:
    chunk_id: int
    count: int
    seed: int


def build_task_specs(simulations: int, chunk_size: int, master_seed: int) -> list:
    return [
        TaskSpec(
            chunk_id=chunk_id,
            count=end - start,
            seed=master_seed,
        )
        for chunk_id, (start, end) in enumerate(
            chunk_ranges(simulations, chunk_size)
        )
    ]


def build_engine_tasks(config, assets, cholesky) -> list:
    weights = np.array([asset.weight for asset in assets], dtype=np.float64)
    means = np.array([asset.annual_return for asset in assets], dtype=np.float64)
    vols = np.array([asset.annual_volatility for asset in assets], dtype=np.float64)
    tasks = []
    for spec in build_task_specs(
        config.simulations,
        config.chunk_size,
        config.master_seed,
    ):
        tasks.append(
            (
                spec.chunk_id,
                spec.count,
                spec.seed,
                config.initial_value,
                config.horizon_years,
                weights,
                means,
                vols,
                cholesky,
            )
        )
    return tasks


def partition_static(tasks: list, worker_count: int) -> list:
    if worker_count < 1:
        raise ValueError("Worker count must be positive.")
    return [
        tasks[index::worker_count]
        for index in range(worker_count)
        if tasks[index::worker_count]
    ]
