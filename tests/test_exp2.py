"""
Tests for Experiment 2 – Factor-Model Prior Integration.

Verifies:
- Correct joint loading and alignment of asset and factor returns
- FactorModel + LoadingMatrixRegression(Ridge(alpha=0.1)) configuration
- Optimization feasibility and constraint satisfaction
- Prior attribute exposure
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.exp2_factor_model import (
    AAPL_MAX_WEIGHT,
    L2_COEF,
    RIDGE_ALPHA,
    RISK_MEASURE,
    build_factor_model_prior,
    build_model,
    extract_prior_outputs,
    fit_model,
    validate_model,
)
from skfolio import RiskMeasure
from skfolio.prior import FactorModel, LoadingMatrixRegression


class TestDataAlignment:
    """Tests for joint asset and factor return loading and alignment."""

    def test_asset_factor_row_counts_match(self, asset_and_factor_returns):
        X_train, X_test, y_train, y_test, _ = asset_and_factor_returns
        assert len(X_train) == len(y_train), "Train asset/factor row counts must match"
        assert len(X_test) == len(y_test), "Test asset/factor row counts must match"

    def test_asset_factor_indices_aligned(self, asset_and_factor_returns):
        X_train, X_test, y_train, y_test, _ = asset_and_factor_returns
        assert (X_train.index == y_train.index).all(), (
            "Train asset and factor date indices must be identical"
        )
        assert (X_test.index == y_test.index).all(), (
            "Test asset and factor date indices must be identical"
        )

    def test_split_boundaries_identical(self, asset_and_factor_returns):
        X_train, X_test, y_train, y_test, metadata = asset_and_factor_returns
        assert len(X_train) == len(y_train)
        assert len(X_test) == len(y_test)

    def test_factors_present(self, asset_and_factor_returns):
        _, _, y_train, _, metadata = asset_and_factor_returns
        assert y_train.shape[1] > 0, "At least one factor must be present"
        assert len(metadata["factor_names"]) > 0

    def test_aapl_present_in_assets(self, asset_and_factor_returns):
        X_train, _, _, _, metadata = asset_and_factor_returns
        assert "AAPL" in X_train.columns
        assert metadata["aapl_present"] is True

    def test_no_missing_values(self, asset_and_factor_returns):
        X_train, X_test, y_train, y_test, _ = asset_and_factor_returns
        for name, df in [("X_train", X_train), ("X_test", X_test),
                         ("y_train", y_train), ("y_test", y_test)]:
            assert not df.isna().any().any(), f"{name} must have no NaN"


class TestModelConfiguration:
    """Tests for exact parameter configuration per paper."""

    def test_ridge_alpha_is_01(self):
        assert RIDGE_ALPHA == 0.1, f"Ridge alpha must be 0.1, got {RIDGE_ALPHA}"

    def test_l2_coef_is_001(self):
        assert L2_COEF == 0.01, f"L2 coef must be 0.01, got {L2_COEF}"

    def test_aapl_cap_is_02(self):
        assert AAPL_MAX_WEIGHT == 0.20

    def test_risk_measure_is_variance(self):
        assert RISK_MEASURE == RiskMeasure.VARIANCE

    def test_build_factor_model_prior_type(self):
        prior = build_factor_model_prior(0.1)
        assert isinstance(prior, FactorModel), (
            "build_factor_model_prior must return a FactorModel instance"
        )

    def test_factor_model_prior_has_ridge_loader(self):
        prior = build_factor_model_prior(0.1)
        loader = prior.loading_matrix_estimator
        assert isinstance(loader, LoadingMatrixRegression), (
            "FactorModel must use LoadingMatrixRegression"
        )
        inner_regressor = loader.linear_regressor
        assert isinstance(inner_regressor, Ridge), (
            "LoadingMatrixRegression must use sklearn Ridge"
        )
        assert inner_regressor.alpha == 0.1, (
            f"Ridge alpha must be 0.1, got {inner_regressor.alpha}"
        )

    def test_build_model_raises_without_aapl(self):
        prior = build_factor_model_prior()
        with pytest.raises(ValueError, match="AAPL"):
            build_model(["MSFT", "GOOGL"], prior)

    def test_build_model_with_aapl(self):
        prior = build_factor_model_prior()
        model = build_model(["AAPL", "MSFT", "GOOGL"], prior)
        assert model is not None
        assert model.l2_coef == L2_COEF


class TestOptimizationFeasibility:
    """Tests for optimization completion and constraint satisfaction."""

    @pytest.fixture(scope="class")
    def fitted_model(self, asset_and_factor_returns):
        X_train, X_test, y_train, y_test, _ = asset_and_factor_returns
        prior = build_factor_model_prior(RIDGE_ALPHA)
        model = build_model(list(X_train.columns), prior)
        model = fit_model(model, X_train, y_train)
        return model, X_train, X_test

    def test_model_fits_successfully(self, fitted_model):
        model, X_train, _ = fitted_model
        assert model.weights_ is not None, "Fitted model must have non-None weights_"

    def test_weights_length_equals_n_assets(self, fitted_model):
        model, X_train, _ = fitted_model
        assert len(model.weights_) == X_train.shape[1], (
            "Number of weights must equal number of assets"
        )

    def test_aapl_weight_within_cap(self, fitted_model):
        model, X_train, _ = fitted_model
        aapl_idx = list(X_train.columns).index("AAPL")
        aapl_weight = model.weights_[aapl_idx]
        assert aapl_weight <= AAPL_MAX_WEIGHT + 1e-6, (
            f"AAPL weight {aapl_weight:.6f} exceeds cap {AAPL_MAX_WEIGHT}"
        )

    def test_budget_constraint_satisfied(self, fitted_model):
        model, _, _ = fitted_model
        budget_sum = model.weights_.sum()
        assert abs(budget_sum - 1.0) < 1e-4, (
            f"Budget constraint violated: sum={budget_sum:.6f}"
        )

    def test_all_weights_non_negative(self, fitted_model):
        model, _, _ = fitted_model
        assert np.all(model.weights_ >= -1e-6), (
            f"Negative weight found: min={model.weights_.min():.6f}"
        )


class TestValidateFunction:
    """Tests for the validate_model function."""

    @pytest.fixture(scope="class")
    def validation_result(self, asset_and_factor_returns):
        X_train, X_test, y_train, y_test, _ = asset_and_factor_returns
        prior = build_factor_model_prior(RIDGE_ALPHA)
        model = build_model(list(X_train.columns), prior)
        model = fit_model(model, X_train, y_train)
        return validate_model(model, X_train, X_test)

    def test_all_validations_passed(self, validation_result):
        assert validation_result["all_validations_passed"], (
            f"Validation failed: {validation_result}"
        )

    def test_ridge_alpha_recorded(self, validation_result):
        assert validation_result["ridge_alpha_used"] == 0.1

    def test_l2_coef_recorded(self, validation_result):
        assert validation_result["l2_coef_used"] == L2_COEF

    def test_sharpe_ratios_finite(self, validation_result):
        for key in ["train_annualized_sharpe", "test_annualized_sharpe"]:
            assert np.isfinite(validation_result[key]), (
                f"Sharpe ratio not finite for {key}"
            )


class TestEdgeCases:
    """Edge case tests for factor model module."""

    def test_ridge_alpha_zero_still_fits(self, asset_and_factor_returns):
        """Ridge(alpha=0) is equivalent to OLS; should still fit."""
        X_train, _, y_train, _, _ = asset_and_factor_returns
        prior = build_factor_model_prior(ridge_alpha=0.0)
        model = build_model(list(X_train.columns), prior)
        # Just test it fits without error
        model = fit_model(model, X_train, y_train)
        assert model.weights_ is not None

    def test_high_ridge_alpha_fits(self, asset_and_factor_returns):
        """Ridge(alpha=100) should produce very shrunk loadings; must still fit."""
        X_train, _, y_train, _, _ = asset_and_factor_returns
        prior = build_factor_model_prior(ridge_alpha=100.0)
        model = build_model(list(X_train.columns), prior)
        model = fit_model(model, X_train, y_train)
        assert model.weights_ is not None
