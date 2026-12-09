import numpy as np
import pytest

from apex.core.market_model import MARKET_SCENARIOS, apply_market_scenario
from apex.core.monte_carlo import simulate_chunk
from apex.core.portfolio import Asset, SimulationConfig, validate_portfolio
from apex.core.random_generator import chunk_ranges, create_rng
from apex.core.risk_metrics import calculate_risk_metrics


ASSETS = (
    Asset("Equity ETF", 0.5, 0.08, 0.18),
    Asset("Gold", 0.3, 0.05, 0.15),
    Asset("Bond ETF", 0.2, 0.04, 0.06),
)
CORRELATION = np.array([
    [1.0, 0.20, 0.10],
    [0.20, 1.0, 0.05],
    [0.10, 0.05, 1.0],
])


def test_apex_execution_reference_chunking():
    ranges = chunk_ranges(105_000, 10_000)
    assert len(ranges) == 11
    assert ranges[-1] == (100_000, 105_000)
    assert sum(end - start for start, end in ranges) == 105_000


def test_apex_random_stream_reproducible_and_independent():
    first = create_rng(42, 7).standard_normal(20)
    repeated = create_rng(42, 7).standard_normal(20)
    other = create_rng(42, 8).standard_normal(20)
    assert np.array_equal(first, repeated)
    assert not np.array_equal(first, other)


def test_apex_simulate_chunk_reproducible():
    corr = validate_portfolio(ASSETS, CORRELATION)
    cholesky = np.linalg.cholesky(corr)
    arguments = (
        3,
        500,
        123,
        100_000.0,
        1.0,
        np.array([0.5, 0.3, 0.2]),
        np.array([0.08, 0.05, 0.04]),
        np.array([0.18, 0.15, 0.06]),
        cholesky,
    )
    first = simulate_chunk(*arguments)
    second = simulate_chunk(*arguments)
    assert np.array_equal(first["returns"], second["returns"])


@pytest.mark.parametrize(
    "correlation",
    [
        np.array([[1.0, 0.9], [0.9, 1.0]]),
        np.array([[1.0, 0.2], [0.2, 0.9]]),
        np.array([[1.0, 1.1], [1.1, 1.0]]),
        np.array([[1.0, 0.99], [0.99, 1.0]]),
    ],
)
def test_apex_invalid_or_wrong_sized_correlations(correlation):
    if correlation.shape == (2, 2):
        with pytest.raises(ValueError):
            validate_portfolio(ASSETS, correlation)
    else:
        with pytest.raises(ValueError):
            validate_portfolio(ASSETS, correlation)


def test_apex_valid_correlation():
    assert np.array_equal(validate_portfolio(ASSETS, CORRELATION), CORRELATION)


def test_apex_known_risk_metrics():
    returns = np.array([-0.20, -0.10, -0.05, 0.0, 0.05, 0.10])
    values = 100_000.0 * (1.0 + returns)
    metrics = calculate_risk_metrics(returns, values, 100_000.0)
    assert metrics["average_return"] == pytest.approx(-1.0 / 30.0)
    assert metrics["probability_of_loss"] == pytest.approx(0.5)
    assert metrics["var_95_amount"] <= metrics["var_99_amount"]
    assert metrics["expected_shortfall_95_amount"] >= 0.0
    assert metrics["worst_observed_portfolio_return"] == pytest.approx(-0.20)
    assert metrics["expected_shortfall_95_loss"] >= metrics["var_95_loss"]
    assert metrics["expected_shortfall_99_loss"] >= metrics["var_99_loss"]


def test_apex_expected_shortfall_uses_exact_empirical_tail_weight():
    returns = np.array([-0.30, -0.20, -0.10, 0.0, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60])
    values = 100_000.0 * (1.0 + returns)

    metrics = calculate_risk_metrics(returns, values, 100_000.0)

    assert metrics["var_95_loss"] == pytest.approx(0.255)
    assert metrics["expected_shortfall_95_loss"] == pytest.approx(0.30)
    assert metrics["expected_shortfall_99_loss"] == pytest.approx(0.30)


@pytest.mark.parametrize(
    "returns,values",
    [
        (np.array([np.nan]), np.array([100_000.0])),
        (np.array([0.0]), np.array([np.inf])),
        (np.array([0.1]), np.array([100_000.0])),
    ],
)
def test_apex_risk_metrics_reject_invalid_or_mismatched_outcomes(returns, values):
    with pytest.raises(ValueError):
        calculate_risk_metrics(returns, values, 100_000.0)


def test_apex_stress_scenarios_are_configurable():
    normal_assets, normal_corr = apply_market_scenario(
        ASSETS, CORRELATION, MARKET_SCENARIOS["Normal Market"]
    )
    crash_assets, crash_corr = apply_market_scenario(
        ASSETS, CORRELATION, MARKET_SCENARIOS["Market Crash"]
    )
    assert np.array_equal(normal_corr, CORRELATION)
    assert crash_assets[0].annual_volatility > normal_assets[0].annual_volatility
    assert crash_assets[0].annual_return < normal_assets[0].annual_return


def test_apex_simulation_config_validation():
    with pytest.raises(ValueError):
        SimulationConfig(simulations=0)
    with pytest.raises(ValueError):
        SimulationConfig(chunk_size=0)


def test_apex_historical_parameters():
    import pandas as pd
    from apex.data.historical_data import estimate_gbm_parameters
    values = pd.DataFrame({
        "Equity": [100, 101, 99, 103, 105],
        "Gold": [50, 49, 51, 52, 51],
        "Bond": [20, 20.1, 20.2, 20.1, 20.3],
    })
    returns, volatilities, correlation = estimate_gbm_parameters(
        values,
        ["Equity", "Gold", "Bond"],
    )
    assert returns.shape == (3,)
    assert volatilities.shape == (3,)
    assert correlation.shape == (3, 3)


def test_apex_historical_parameters_match_gbm_log_return_convention():
    import pandas as pd
    from apex.data.historical_data import estimate_gbm_parameters

    prices = pd.DataFrame({"Asset": [100.0, 110.0, 99.0, 108.9]})
    expected_log_returns = np.diff(np.log(prices["Asset"].to_numpy()))
    expected_volatility = expected_log_returns.std(ddof=1)
    expected_mu = expected_log_returns.mean() + 0.5 * expected_volatility**2

    means, volatilities, _ = estimate_gbm_parameters(prices, ["Asset"], 1)

    assert means[0] == pytest.approx(expected_mu)
    assert volatilities[0] == pytest.approx(expected_volatility)


def test_apex_historical_parameters_reject_nonpositive_prices():
    import pandas as pd
    from apex.data.historical_data import estimate_gbm_parameters

    with pytest.raises(ValueError, match="strictly positive"):
        estimate_gbm_parameters(
            pd.DataFrame({"Asset": [100.0, 0.0, 110.0]}),
            ["Asset"],
        )


def test_apex_invalid_confidence_level_rejected():
    with pytest.raises(ValueError, match="Confidence level"):
        SimulationConfig(confidence_level=1.0)
