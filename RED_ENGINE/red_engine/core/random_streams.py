import numpy as np

def chunk_seed(master_seed: int, chunk_id: int):
    # Seed identity is tied to the chunk, not to the worker that executes it.
    # spawn_key gives each chunk a deterministic independent child stream in O(1).
    # It avoids constructing all preceding child seeds for large chunk counts.
    return np.random.SeedSequence(int(master_seed), spawn_key=(int(chunk_id),))

def chunk_ranges(total: int, chunk_size: int):
    if total <= 0 or chunk_size <= 0:
        raise ValueError("Total simulations and chunk size must be positive.")
    return [(start, min(start + chunk_size, total))
            for start in range(0, total, chunk_size)]
