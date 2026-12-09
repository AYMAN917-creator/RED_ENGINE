import numpy as np


def chunk_seed(master_seed: int, chunk_id: int) -> np.random.SeedSequence:
    if master_seed < 0:
        raise ValueError("Master seed must be non-negative.")
    if chunk_id < 0:
        raise ValueError("Chunk ID must be non-negative.")
    return np.random.SeedSequence(
        int(master_seed),
        spawn_key=(int(chunk_id),),
    )


def create_rng(master_seed: int, chunk_id: int) -> np.random.Generator:
    return np.random.default_rng(chunk_seed(master_seed, chunk_id))


def chunk_ranges(total: int, chunk_size: int) -> list[tuple[int, int]]:
    if total <= 0 or chunk_size <= 0:
        raise ValueError("Total simulations and chunk size must be positive.")
    return [
        (start, min(start + chunk_size, total))
        for start in range(0, total, chunk_size)
    ]

