"""
Shared pytest fixtures for all experiment tests.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))


@pytest.fixture(scope="session")
def sp500_returns():
    """Load and split the bundled S&P 500 returns (session-scoped for speed)."""
    from data.load_data import get_asset_returns
    X_train, X_test, metadata = get_asset_returns(test_size=0.2)
    return X_train, X_test, metadata


@pytest.fixture(scope="session")
def asset_and_factor_returns():
    """Load and split bundled asset + factor returns (session-scoped)."""
    from data.load_data import get_asset_and_factor_returns
    X_train, X_test, y_train, y_test, metadata = get_asset_and_factor_returns(
        test_size=0.2
    )
    return X_train, X_test, y_train, y_test, metadata


@pytest.fixture(scope="session")
def small_returns():
    """Small synthetic return matrix for fast unit tests."""
    rng = np.random.default_rng(42)
    n_obs, n_assets = 400, 5
    prices = pd.DataFrame(
        np.exp(np.cumsum(rng.normal(0.0005, 0.01, size=(n_obs, n_assets)), axis=0)),
        columns=["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA"],
    )
    from skfolio.preprocessing import prices_to_returns
    X = prices_to_returns(prices)
    return X
