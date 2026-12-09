import numpy as np

from .random_generator import create_rng


def simulate_chunk(
    chunk_id,
    count,
    master_seed,
    initial_value,
    horizon,
    weights,
    means,
    volatilities,
    cholesky,
):
    if not isinstance(count, (int, np.integer)) or count <= 0:
        raise ValueError("Chunk count must be positive.")

    weights = np.asarray(weights, dtype=np.float64)
    means = np.asarray(means, dtype=np.float64)
    volatilities = np.asarray(volatilities, dtype=np.float64)
    cholesky = np.asarray(cholesky, dtype=np.float64)
    if weights.ndim != 1 or weights.size < 3:
        raise ValueError("At least three one-dimensional asset weights are required.")
    if means.shape != weights.shape or volatilities.shape != weights.shape:
        raise ValueError("Weights, returns, and volatilities must have matching shapes.")
    if cholesky.shape != (weights.size, weights.size):
        raise ValueError("Cholesky factor dimensions must match the asset count.")
    if (
        not np.all(np.isfinite(weights))
        or np.any(weights < 0)
        or not np.isclose(weights.sum(), 1.0, atol=1e-8)
    ):
        raise ValueError("Asset weights must be finite, non-negative, and sum to 1.")
    if not np.all(np.isfinite(means)):
        raise ValueError("Expected returns must be finite.")
    if not np.all(np.isfinite(volatilities)) or np.any(volatilities < 0):
        raise ValueError("Volatilities must be finite and non-negative.")
    if not np.all(np.isfinite(cholesky)):
        raise ValueError("Cholesky factor must contain only finite values.")
    if not np.isfinite(initial_value) or initial_value <= 0:
        raise ValueError("Initial portfolio value must be positive.")
    if not np.isfinite(horizon) or horizon <= 0:
        raise ValueError("Investment horizon must be positive.")

    rng = create_rng(master_seed, chunk_id)
    independent = rng.standard_normal((int(count), len(weights)))
    correlated = independent @ cholesky.T

    drift = (means - 0.5 * volatilities**2) * horizon
    diffusion = volatilities * np.sqrt(horizon) * correlated
    with np.errstate(over="raise", invalid="raise"):
        asset_returns = np.expm1(drift + diffusion)
    portfolio_returns = asset_returns @ weights
    terminal_values = initial_value * (1.0 + portfolio_returns)
    if not np.all(np.isfinite(portfolio_returns)) or not np.all(np.isfinite(terminal_values)):
        raise FloatingPointError("Simulation produced non-finite portfolio outcomes.")

    return {
        "chunk_id": int(chunk_id),
        "returns": portfolio_returns.astype(np.float64, copy=False),
        "terminal_values": terminal_values.astype(np.float64, copy=False),
        "count": int(count),
    }

