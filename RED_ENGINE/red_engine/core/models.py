from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class Asset:
    name: str
    weight: float
    annual_return: float
    annual_volatility: float

@dataclass(frozen=True)
class SimulationConfig:
    initial_value: float = 100_000.0
    horizon_years: float = 1.0
    simulations: int = 100_000
    chunk_size: int = 10_000
    master_seed: int = 42
    confidence_level: float = 0.95

def validate_portfolio(assets, correlation):
    if len(assets) < 3:
        raise ValueError("The portfolio must contain at least three assets.")
    weights = np.array([a.weight for a in assets], dtype=float)
    if np.any(weights < 0) or not np.isclose(weights.sum(), 1.0, atol=1e-8):
        raise ValueError("Asset weights must be non-negative and sum to 1.0.")
    corr = np.asarray(correlation, dtype=float)
    n = len(assets)
    if corr.shape != (n, n):
        raise ValueError(f"Correlation matrix must have shape ({n}, {n}).")
    if not np.allclose(corr, corr.T, atol=1e-10):
        raise ValueError("Correlation matrix must be symmetric.")
    if not np.allclose(np.diag(corr), 1.0, atol=1e-10):
        raise ValueError("Correlation matrix diagonal must contain ones.")
    if np.any(np.abs(corr) > 1.0):
        raise ValueError("Correlation values must be between -1 and 1.")
    try:
        np.linalg.cholesky(corr)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Correlation matrix must be positive definite.") from exc
    return corr
