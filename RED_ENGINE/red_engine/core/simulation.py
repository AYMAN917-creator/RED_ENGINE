import numpy as np
from .random_streams import chunk_seed

def simulate_chunk(chunk_id, count, master_seed, initial_value, horizon,
                   weights, means, volatilities, cholesky):
    rng = np.random.default_rng(chunk_seed(master_seed, chunk_id))
    z = rng.standard_normal((count, len(weights)))
    correlated = z @ cholesky.T
    drift = (means - 0.5 * volatilities**2) * horizon
    diffusion = volatilities * np.sqrt(horizon) * correlated
    asset_returns = np.expm1(drift + diffusion)
    portfolio_returns = asset_returns @ weights
    terminal_values = initial_value * (1.0 + portfolio_returns)
    return {
        "chunk_id": int(chunk_id),
        "returns": portfolio_returns.astype(np.float64, copy=False),
        "terminal_values": terminal_values.astype(np.float64, copy=False),
        "count": int(count),
    }

def risk_summary(returns, terminal_values, initial_value, confidence=0.95):
    returns = np.asarray(returns, dtype=np.float64)
    terminal_values = np.asarray(terminal_values, dtype=np.float64)
    if returns.size == 0:
        raise ValueError("No simulation outcomes were produced.")
    def tail_metrics(level):
        q = float(np.quantile(returns, 1.0 - level, method='linear'))
        tail = returns[returns <= q]
        var_loss = max(0.0, -q)
        es_loss = max(0.0, float(-tail.mean()))
        return var_loss, var_loss * initial_value, es_loss, es_loss * initial_value

    var95_loss, var95_amount, es95_loss, es95_amount = tail_metrics(.95)
    var99_loss, var99_amount, es99_loss, es99_amount = tail_metrics(.99)
    q01 = float(np.quantile(returns, .01, method='linear'))
    worst_1 = returns[returns <= q01]
    return {
        "simulations": int(returns.size),
        "average_return": float(returns.mean()),
        "probability_of_loss": float(np.mean(returns < 0.0)),
        "var_loss": var95_loss,
        "var_amount": var95_amount,
        "var_95_loss": var95_loss,
        "var_95_amount": var95_amount,
        "var_99_loss": var99_loss,
        "var_99_amount": var99_amount,
        "expected_shortfall_loss": es95_loss,
        "expected_shortfall_amount": es95_amount,
        "expected_shortfall_95_loss": es95_loss,
        "expected_shortfall_95_amount": es95_amount,
        "expected_shortfall_99_loss": es99_loss,
        "expected_shortfall_99_amount": es99_amount,
        "worst_1pct_average_return": float(worst_1.mean()),
        "worst_1pct_average_value": float(terminal_values[returns <= q01].mean()),
        "worst_observed_portfolio_value": float(terminal_values.min()),
        "worst_observed_portfolio_return": float(returns.min()),
        "mean_terminal_value": float(terminal_values.mean()),
        "confidence_level": float(confidence),
    }
