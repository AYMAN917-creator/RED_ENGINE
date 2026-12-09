from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class Asset:
    name: str
    weight: float
    annual_return: float
    annual_volatility: float

    def __post_init__(self):
        if not self.name or not self.name.strip():
            raise ValueError("Asset name cannot be empty.")
        if not np.isfinite(self.weight) or self.weight < 0:
            raise ValueError("Asset weight must be a finite non-negative value.")
        if not np.isfinite(self.annual_return):
            raise ValueError("Annual return must be finite.")
        if not np.isfinite(self.annual_volatility) or self.annual_volatility < 0:
            raise ValueError("Annual volatility must be finite and non-negative.")


@dataclass(frozen=True)
class Portfolio:
    initial_value: float
    horizon_years: float
    assets: tuple

    def __post_init__(self):
        if not np.isfinite(self.initial_value) or self.initial_value <= 0:
            raise ValueError("Initial portfolio value must be positive.")
        if not np.isfinite(self.horizon_years) or self.horizon_years <= 0:
            raise ValueError("Investment horizon must be positive.")
        if len(self.assets) < 3:
            raise ValueError("The portfolio must contain at least three assets.")


@dataclass(frozen=True)
class SimulationConfig:
    initial_value: float = 100_000.0
    horizon_years: float = 1.0
    simulations: int = 100_000
    chunk_size: int = 10_000
    master_seed: int = 42
    confidence_level: float = 0.95

    def __post_init__(self):
        if not np.isfinite(self.initial_value) or self.initial_value <= 0:
            raise ValueError("Initial portfolio value must be positive.")
        if not np.isfinite(self.horizon_years) or self.horizon_years <= 0:
            raise ValueError("Investment horizon must be positive.")
        if not isinstance(self.simulations, (int, np.integer)) or self.simulations <= 0:
            raise ValueError("Simulation count must be a positive integer.")
        if not isinstance(self.chunk_size, (int, np.integer)) or self.chunk_size <= 0:
            raise ValueError("Chunk size must be a positive integer.")
        if not isinstance(self.master_seed, (int, np.integer)) or self.master_seed < 0:
            raise ValueError("Master seed must be a non-negative integer.")
        if (
            not np.isfinite(self.confidence_level)
            or not 0.0 < self.confidence_level < 1.0
        ):
            raise ValueError("Confidence level must be between 0 and 1.")


def validate_portfolio(assets: Iterable[Asset], correlation) -> np.ndarray:
    assets = list(assets)
    if len(assets) < 3:
        raise ValueError("The portfolio must contain at least three assets.")

    weights = np.array([asset.weight for asset in assets], dtype=np.float64)
    if np.any(weights < 0) or not np.isclose(weights.sum(), 1.0, atol=1e-8):
        raise ValueError("Asset weights must be non-negative and sum to 1.0.")

    corr = np.asarray(correlation, dtype=np.float64)
    n = len(assets)
    if corr.shape != (n, n):
        raise ValueError(f"Correlation matrix must have shape ({n}, {n}).")
    if not np.all(np.isfinite(corr)):
        raise ValueError("Correlation matrix values must be finite.")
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

