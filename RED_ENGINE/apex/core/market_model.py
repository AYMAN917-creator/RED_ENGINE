from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .portfolio import Asset


@dataclass(frozen=True)
class MarketScenario:
    name: str
    return_shock: float = 0.0
    volatility_multiplier: float = 1.0
    correlation_shock: float = 0.0


MARKET_SCENARIOS = {
    "Normal Market": MarketScenario("Normal Market"),
    "Market Crash": MarketScenario("Market Crash", return_shock=-0.12, volatility_multiplier=1.35),
    "High Volatility": MarketScenario("High Volatility", return_shock=-0.03, volatility_multiplier=1.75),
    "Economic Crisis": MarketScenario(
        "Economic Crisis",
        return_shock=-0.18,
        volatility_multiplier=2.0,
        correlation_shock=0.15,
    ),
}


def apply_market_scenario(
    assets: Iterable[Asset],
    correlation: np.ndarray,
    scenario: MarketScenario,
):
    assets = list(assets)
    adjusted_assets = [
        Asset(
            name=asset.name,
            weight=asset.weight,
            annual_return=asset.annual_return + scenario.return_shock,
            annual_volatility=asset.annual_volatility * scenario.volatility_multiplier,
        )
        for asset in assets
    ]

    corr = np.asarray(correlation, dtype=np.float64).copy()
    if scenario.correlation_shock:
        off_diagonal = ~np.eye(len(adjusted_assets), dtype=bool)
        corr[off_diagonal] = np.clip(
            corr[off_diagonal] + scenario.correlation_shock,
            -0.95,
            0.95,
        )
        # Symmetrically restore diagonal values after applying the off-diagonal shock.
        np.fill_diagonal(corr, 1.0)

    try:
        np.linalg.cholesky(corr)
    except np.linalg.LinAlgError as exc:
        raise ValueError(
            "Stress-test correlation matrix is not positive definite."
        ) from exc
    return adjusted_assets, corr
