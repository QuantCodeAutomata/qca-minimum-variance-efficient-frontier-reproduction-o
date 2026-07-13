"""
Data loading utilities for portfolio optimization experiments.

Uses the exact built-in datasets shipped with skfolio.
# Using skfolio datasets — Context7 confirmed
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# Using skfolio datasets — Context7 confirmed
from skfolio.datasets import load_sp500_dataset, load_factors_dataset
from skfolio.preprocessing import prices_to_returns


RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def load_sp500_prices() -> pd.DataFrame:
    """Load the bundled S&P 500 price dataset from skfolio.

    Returns
    -------
    pd.DataFrame
        Price DataFrame with DatetimeIndex and asset columns.
    """
    prices = load_sp500_dataset()
    return prices


def load_factor_prices() -> pd.DataFrame:
    """Load the bundled factor price dataset from skfolio.

    Returns
    -------
    pd.DataFrame
        Factor price DataFrame with DatetimeIndex and factor columns.
    """
    factor_prices = load_factors_dataset()
    return factor_prices


def get_asset_returns(
    test_size: float = 0.2,
) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Load S&P 500 prices, convert to returns, and chronologically split.

    Parameters
    ----------
    test_size : float, optional
        Fraction of data to reserve for testing, by default 0.2.

    Returns
    -------
    X_train : pd.DataFrame
        Training asset returns.
    X_test : pd.DataFrame
        Testing asset returns.
    metadata : dict
        Dataset metadata including shape, date coverage, and missingness.
    """
    prices = load_sp500_prices()

    # Record pre-return-conversion metadata
    n_assets = prices.shape[1]
    n_obs_prices = prices.shape[0]
    missing_before = int(prices.isna().sum().sum())

    # Convert prices to returns using skfolio's utility
    # Custom — Context7 found no library equivalent for simple price-to-returns splitting
    X = prices_to_returns(prices)

    missing_after = int(X.isna().sum().sum())

    # Chronological 80/20 split with shuffle=False to preserve time order
    X_train, X_test = train_test_split(X, test_size=test_size, shuffle=False)

    split_boundary_idx = len(X_train)
    split_date = X.index[split_boundary_idx - 1]

    metadata = {
        "dataset": "skfolio_sp500_bundled",
        "start_date": str(X.index[0].date()),
        "end_date": str(X.index[-1].date()),
        "n_assets": n_assets,
        "asset_names": list(prices.columns),
        "n_obs_prices": n_obs_prices,
        "n_obs_returns": len(X),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "split_boundary_date": str(split_date.date()),
        "split_boundary_idx": split_boundary_idx,
        "missing_before_return_conversion": missing_before,
        "missing_after_return_conversion": missing_after,
        "aapl_present": "AAPL" in prices.columns,
        "test_size": test_size,
    }

    return X_train, X_test, metadata


def get_asset_and_factor_returns(
    test_size: float = 0.2,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Load and jointly convert asset + factor prices to returns, then split.

    Parameters
    ----------
    test_size : float, optional
        Fraction of data to reserve for testing, by default 0.2.

    Returns
    -------
    X_train : pd.DataFrame
        Training asset returns.
    X_test : pd.DataFrame
        Testing asset returns.
    y_train : pd.DataFrame
        Training factor returns.
    y_test : pd.DataFrame
        Testing factor returns.
    metadata : dict
        Dataset metadata.
    """
    prices = load_sp500_prices()
    factor_prices = load_factor_prices()

    # Joint conversion preserves date alignment as defined by skfolio
    # Using skfolio prices_to_returns — Context7 confirmed
    X, y = prices_to_returns(prices, factor_prices)

    assert X.shape[0] == y.shape[0], "Asset and factor return rows must match"
    assert (X.index == y.index).all(), "Asset and factor date indices must align"

    # Chronological split with identical boundaries
    X_train, X_test = train_test_split(X, test_size=test_size, shuffle=False)
    y_train, y_test = train_test_split(y, test_size=test_size, shuffle=False)

    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)

    split_boundary_idx = len(X_train)
    split_date = X.index[split_boundary_idx - 1]

    metadata = {
        "dataset": "skfolio_sp500_and_factors_bundled",
        "asset_start_date": str(X.index[0].date()),
        "asset_end_date": str(X.index[-1].date()),
        "factor_names": list(y.columns),
        "n_assets": X.shape[1],
        "n_factors": y.shape[1],
        "n_obs_total": len(X),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "split_boundary_date": str(split_date.date()),
        "split_boundary_idx": split_boundary_idx,
        "shared_date_coverage": f"{X.index[0].date()} to {X.index[-1].date()}",
        "aapl_present": "AAPL" in prices.columns,
    }

    return X_train, X_test, y_train, y_test, metadata


def save_metadata(metadata: dict, filename: str) -> None:
    """Save metadata dictionary as a JSON file in the results directory.

    Parameters
    ----------
    metadata : dict
        Metadata to save.
    filename : str
        Filename (without directory path).
    """
    filepath = RESULTS_DIR / filename
    with open(filepath, "w") as f:
        json.dump(metadata, f, indent=2, default=str)
    print(f"Metadata saved to {filepath}")
