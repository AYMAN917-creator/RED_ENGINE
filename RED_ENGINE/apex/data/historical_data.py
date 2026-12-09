from io import BytesIO

import numpy as np
import pandas as pd


def read_historical_csv(file) -> pd.DataFrame:
    if hasattr(file, "read"):
        frame = pd.read_csv(file)
    elif isinstance(file, bytes):
        frame = pd.read_csv(BytesIO(file))
    else:
        frame = pd.read_csv(file)
    if frame.empty:
        raise ValueError("Historical CSV is empty.")
    return frame


def estimate_gbm_parameters(
    frame: pd.DataFrame,
    price_columns: list[str],
    periods_per_year: int = 252,
):
    if not price_columns or len(set(price_columns)) != len(price_columns):
        raise ValueError("Select one or more distinct historical price columns.")
    missing = [column for column in price_columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing historical price columns: {', '.join(missing)}")
    if not isinstance(periods_per_year, (int, np.integer)) or periods_per_year <= 0:
        raise ValueError("Periods per year must be a positive integer.")

    prices = frame[price_columns].apply(pd.to_numeric, errors="coerce")
    prices = prices.replace([np.inf, -np.inf], np.nan).dropna()
    if len(prices) < 2:
        raise ValueError("At least two complete historical observations are required.")
    if (prices <= 0).any().any():
        raise ValueError("Historical prices must be strictly positive.")

    log_returns = np.log(prices).diff().dropna()
    if log_returns.empty:
        raise ValueError("Historical CSV has no valid return observations.")

    volatilities = log_returns.std(ddof=1).to_numpy() * np.sqrt(periods_per_year)
    # GBM's mu is the annualized log-return mean plus half the annual variance.
    expected_returns = (
        log_returns.mean().to_numpy() * periods_per_year
        + 0.5 * volatilities**2
    )
    correlation = log_returns.corr().to_numpy(dtype=np.float64, copy=True)
    if not np.all(np.isfinite(correlation)):
        raise ValueError(
            "Historical correlation is undefined for a constant or insufficiently "
            "variable asset series."
        )
    np.fill_diagonal(correlation, 1.0)
    try:
        np.linalg.cholesky(correlation)
    except np.linalg.LinAlgError:
        raise ValueError(
            "Historical correlation is not positive definite; select less "
            "collinear price series or edit the correlation matrix manually."
        ) from None

    return (
        expected_returns,
        volatilities,
        correlation,
    )
