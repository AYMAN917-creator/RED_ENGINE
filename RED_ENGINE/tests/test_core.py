import numpy as np
import pytest
from red_engine.core.models import Asset, SimulationConfig, validate_portfolio
from red_engine.core.random_streams import chunk_ranges
from red_engine.core.simulation import simulate_chunk, risk_summary

ASSETS = [
    Asset("Equity ETF", .5, .08, .18),
    Asset("Gold", .3, .05, .15),
    Asset("Bond ETF", .2, .04, .06),
]
CORR = np.array([[1, .2, .1], [.2, 1, .05], [.1, .05, 1]], dtype=float)

def test_chunk_ranges_uneven():
    ranges = chunk_ranges(105, 10)
    assert len(ranges) == 11
    assert ranges[-1] == (100, 105)
    assert sum(b-a for a,b in ranges) == 105

def test_seeded_chunk_reproducible():
    corr = validate_portfolio(ASSETS, CORR)
    L = np.linalg.cholesky(corr)
    args = (3, 500, 123, 100000., 1., np.array([.5,.3,.2]),
            np.array([.08,.05,.04]), np.array([.18,.15,.06]), L)
    a = simulate_chunk(*args)
    b = simulate_chunk(*args)
    assert np.array_equal(a["returns"], b["returns"])

def test_different_chunks_have_different_streams():
    corr = np.linalg.cholesky(CORR)
    common = (100, 123, 100000., 1., np.array([.5,.3,.2]),
              np.array([.08,.05,.04]), np.array([.18,.15,.06]), corr)
    a = simulate_chunk(0, *common)
    b = simulate_chunk(1, *common)
    assert not np.array_equal(a["returns"], b["returns"])

def test_portfolio_requires_three_assets():
    with pytest.raises(ValueError):
        validate_portfolio(ASSETS[:2], np.eye(2))

def test_risk_summary():
    returns = np.array([.10, .05, 0., -.05, -.10, -.20, .02, .03, -.01, .04])
    values = 1000 * (1 + returns)
    result = risk_summary(returns, values, 1000, .90)
    assert result["simulations"] == 10
    assert 0 <= result["probability_of_loss"] <= 1
    assert result["var_amount"] >= 0


def test_sequential_and_multiprocessing_match_with_chunk_seeded_streams():
    from red_engine.execution.engines import run_sequential, run_multiprocessing
    from red_engine.core.models import SimulationConfig
    config = SimulationConfig(100000., 1., 101, 25, 77, .95)
    corr = validate_portfolio(ASSETS, CORR)
    seq = run_sequential(config, ASSETS, np.linalg.cholesky(corr))
    par = run_multiprocessing(config, ASSETS, np.linalg.cholesky(corr), 2, 'Dynamic')
    assert np.array_equal(seq[0], par[0])
    assert np.array_equal(seq[1], par[1])


def test_static_and_dynamic_scheduling_match():
    from red_engine.execution.engines import run_multiprocessing
    from red_engine.core.models import SimulationConfig
    config = SimulationConfig(100000., 1., 103, 20, 99, .95)
    chol = np.linalg.cholesky(validate_portfolio(ASSETS, CORR))
    dynamic = run_multiprocessing(config, ASSETS, chol, 2, 'Dynamic')
    static = run_multiprocessing(config, ASSETS, chol, 2, 'Static')
    assert np.array_equal(dynamic[0], static[0])
    assert np.array_equal(dynamic[1], static[1])
    assert len(static[2]) == 6
