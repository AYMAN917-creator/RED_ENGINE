import numpy as np


def _empirical_lower_tail_mean(values, tail_probability):
    """Integrate the empirical quantile function over the lower tail."""
    ordered = np.sort(values)
    tail_count = tail_probability * ordered.size
    whole_count = int(np.floor(tail_count))
    fractional_count = tail_count - whole_count
    tail_sum = float(ordered[:whole_count].sum())
    if fractional_count > 0:
        tail_sum += fractional_count * float(ordered[whole_count])
    return tail_sum / tail_count


def _tail_metrics(returns, terminal_values, initial_value, confidence):
    alpha = 1.0 - confidence
    quantile_return = float(np.quantile(returns, alpha, method="linear"))

    var_return_loss = max(0.0, -quantile_return)
    es_return_loss = max(
        0.0,
        -_empirical_lower_tail_mean(returns, alpha),
    )
    return (
        var_return_loss,
        var_return_loss * initial_value,
        es_return_loss,
        es_return_loss * initial_value,
    )


def calculate_risk_metrics(returns, terminal_values, initial_value):
    returns = np.asarray(returns, dtype=np.float64)
    terminal_values = np.asarray(terminal_values, dtype=np.float64)

    if returns.ndim != 1 or terminal_values.ndim != 1:
        raise ValueError("Portfolio outcomes must be one-dimensional arrays.")
    if returns.size == 0 or terminal_values.size != returns.size:
        raise ValueError("Returns and terminal values must contain matching outcomes.")
    if not np.isfinite(initial_value) or initial_value <= 0:
        raise ValueError("Initial portfolio value must be positive.")
    if not np.all(np.isfinite(returns)) or not np.all(np.isfinite(terminal_values)):
        raise ValueError("Portfolio outcomes must contain only finite values.")
    if not np.allclose(
        terminal_values,
        initial_value * (1.0 + returns),
        rtol=1e-12,
        atol=1e-10,
    ):
        raise ValueError("Terminal values must correspond to the supplied returns.")

    var95_loss, var95_amount, es95_loss, es95_amount = _tail_metrics(
        returns, terminal_values, initial_value, 0.95
    )
    var99_loss, var99_amount, es99_loss, es99_amount = _tail_metrics(
        returns, terminal_values, initial_value, 0.99
    )

    minimum_value_index = int(np.argmin(terminal_values))
    minimum_return_index = int(np.argmin(returns))

    return {
        "simulations": int(returns.size),
        "average_return": float(np.mean(returns)),
        "probability_of_loss": float(np.mean(returns < 0.0)),
        "var_loss": var95_loss,
        "var_amount": var95_amount,
        "expected_shortfall_loss": es95_loss,
        "expected_shortfall_amount": es95_amount,
        "var_95_loss": var95_loss,
        "var_95_amount": var95_amount,
        "var_99_loss": var99_loss,
        "var_99_amount": var99_amount,
        "expected_shortfall_95_loss": es95_loss,
        "expected_shortfall_95_amount": es95_amount,
        "expected_shortfall_99_loss": es99_loss,
        "expected_shortfall_99_amount": es99_amount,
        "worst_1pct_average_return": float(
            _empirical_lower_tail_mean(returns, 0.01)
        ),
        "worst_1pct_average_value": float(
            _empirical_lower_tail_mean(terminal_values, 0.01)
        ),
        "worst_observed_portfolio_value": float(terminal_values[minimum_value_index]),
        "worst_observed_portfolio_return": float(returns[minimum_return_index]),
        "mean_terminal_value": float(np.mean(terminal_values)),
    }

