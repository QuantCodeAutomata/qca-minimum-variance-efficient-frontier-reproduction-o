"""
Tests for Experiment 1 – Minimum-Variance Efficient Frontier.

Verifies methodology adherence including:
- Correct data loading and chronological split
- Model configuration (l2_coef, aapl cap, frontier size)
- Constraint satisfaction across all 100 frontier portfolios
- Qualitative dominance claim validation
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.exp1_efficient_frontier import (
    AAPL_MAX_WEIGHT,
    EFFICIENT_FRONTIER_SIZE,
    L2_COEF,
    RISK_MEASURE,
    build_model,
    compare_frontiers,
    evaluate_frontiers,
    fit_model,
    validate_frontier,
)
from skfolio import RiskMeasure


class TestDataLoading:
    """Tests for data loading and splitting."""

    def test_sp500_returns_shape(self, sp500_returns):
        X_train, X_test, metadata = sp500_returns
        assert X_train.shape[0] > 0, "Train set must be non-empty"
        assert X_test.shape[0] > 0, "Test set must be non-empty"
        assert X_train.shape[1] == X_test.shape[1], "Asset count must match"

    def test_chronological_split_no_shuffle(self, sp500_returns):
        """Verify 80/20 split with shuffle=False preserves chronological order."""
        X_train, X_test, metadata = sp500_returns
        # Train must end before test starts
        assert X_train.index[-1] < X_test.index[0], (
            "Train period must end before test period begins (no shuffle)"
        )

    def test_split_ratio_approximately_80_20(self, sp500_returns):
        X_train, X_test, metadata = sp500_returns
        n_total = len(X_train) + len(X_test)
        test_fraction = len(X_test) / n_total
        assert abs(test_fraction - 0.2) < 0.02, (
            f"Test fraction {test_fraction:.3f} deviates from 0.2 by more than 2%"
        )

    def test_aapl_present(self, sp500_returns):
        X_train, X_test, metadata = sp500_returns
        assert "AAPL" in X_train.columns, "AAPL must be present in train set"
        assert metadata["aapl_present"] is True

    def test_no_missing_values_after_conversion(self, sp500_returns):
        X_train, X_test, metadata = sp500_returns
        assert not X_train.isna().any().any(), "Train returns must have no NaN"
        assert not X_test.isna().any().any(), "Test returns must have no NaN"

    def test_metadata_keys(self, sp500_returns):
        _, _, metadata = sp500_returns
        required_keys = [
            "n_assets", "n_train", "n_test", "aapl_present",
            "split_boundary_date", "missing_before_return_conversion",
        ]
        for key in required_keys:
            assert key in metadata, f"Metadata missing key: {key}"


class TestModelConfiguration:
    """Tests for model configuration fidelity to paper."""

    def test_risk_measure_is_variance(self):
        assert RISK_MEASURE == RiskMeasure.VARIANCE, (
            "Risk measure must be VARIANCE per paper"
        )

    def test_l2_coef_is_001(self):
        assert L2_COEF == 0.01, f"L2 coef must be 0.01, got {L2_COEF}"

    def test_aapl_cap_is_02(self):
        assert AAPL_MAX_WEIGHT == 0.20, (
            f"AAPL cap must be 0.20, got {AAPL_MAX_WEIGHT}"
        )

    def test_frontier_size_is_100(self):
        assert EFFICIENT_FRONTIER_SIZE == 100, (
            f"Frontier size must be 100, got {EFFICIENT_FRONTIER_SIZE}"
        )

    def test_build_model_raises_without_aapl(self):
        """build_model must raise ValueError when AAPL is not in asset list."""
        with pytest.raises(ValueError, match="AAPL"):
            build_model(["MSFT", "GOOGL", "AMZN"])

    def test_build_model_with_aapl(self):
        asset_names = ["AAPL", "MSFT", "GOOGL"]
        model = build_model(asset_names)
        assert model is not None
        assert model.l2_coef == L2_COEF
        assert model.efficient_frontier_size == EFFICIENT_FRONTIER_SIZE


class TestFrontierConstraints:
    """Tests that all frontier portfolios satisfy the stated constraints."""

    @pytest.fixture(scope="class")
    def fitted_results(self, sp500_returns):
        X_train, X_test, _ = sp500_returns
        model = build_model(list(X_train.columns))
        model = fit_model(model, X_train)
        pop_train, pop_test = evaluate_frontiers(model, X_train, X_test)
        return pop_train, pop_test

    def test_exactly_100_frontier_portfolios(self, fitted_results):
        pop_train, _ = fitted_results
        assert len(pop_train) == EFFICIENT_FRONTIER_SIZE, (
            f"Expected {EFFICIENT_FRONTIER_SIZE} portfolios, got {len(pop_train)}"
        )

    def test_aapl_weight_never_exceeds_cap(self, fitted_results):
        pop_train, _ = fitted_results
        asset_names = list(pop_train[0].assets)
        aapl_idx = asset_names.index("AAPL")
        weights_matrix = np.array([p.weights for p in pop_train])
        aapl_weights = weights_matrix[:, aapl_idx]
        assert np.all(aapl_weights <= AAPL_MAX_WEIGHT + 1e-6), (
            f"AAPL weight violated cap: max={aapl_weights.max():.6f}"
        )

    def test_budget_constraint_satisfied(self, fitted_results):
        pop_train, _ = fitted_results
        weights_matrix = np.array([p.weights for p in pop_train])
        budget_sums = weights_matrix.sum(axis=1)
        assert np.allclose(budget_sums, 1.0, atol=1e-4), (
            f"Budget constraint violated: sums range "
            f"[{budget_sums.min():.6f}, {budget_sums.max():.6f}]"
        )

    def test_all_weights_non_negative(self, fitted_results):
        """Default long-only: all weights should be >= 0."""
        pop_train, _ = fitted_results
        weights_matrix = np.array([p.weights for p in pop_train])
        assert np.all(weights_matrix >= -1e-6), (
            f"Negative weight found: min={weights_matrix.min():.6f}"
        )


class TestValidateFunction:
    """Tests for the validate_frontier utility function."""

    @pytest.fixture(scope="class")
    def populations(self, sp500_returns):
        X_train, X_test, _ = sp500_returns
        model = build_model(list(X_train.columns))
        model = fit_model(model, X_train)
        pop_train, pop_test = evaluate_frontiers(model, X_train, X_test)
        return pop_train, pop_test

    def test_validate_returns_all_passed(self, populations):
        pop_train, pop_test = populations
        validation = validate_frontier(pop_train, pop_test)
        assert validation["all_validations_passed"], (
            f"Validation failed: {validation}"
        )

    def test_validate_aapl_max_field(self, populations):
        pop_train, pop_test = populations
        validation = validate_frontier(pop_train, pop_test)
        assert validation["aapl_max_weight_observed"] <= AAPL_MAX_WEIGHT + 1e-6


class TestFrontierDominance:
    """Tests for the qualitative train-dominates-test claim.

    The paper claims the training efficient frontier dominates the test frontier.
    Dominance is assessed across three complementary dimensions:
      1. Mean-return dominance: train mean > test mean (may not hold in bull markets)
      2. Risk dominance: train std < test std (core overfitting signal for min-variance)
      3. Sharpe dominance: train Sharpe > test Sharpe
    The composite flag is True if ANY dimension shows dominance.
    """

    @pytest.fixture(scope="class")
    def comparison(self, sp500_returns):
        X_train, X_test, _ = sp500_returns
        model = build_model(list(X_train.columns))
        model = fit_model(model, X_train)
        pop_train, pop_test = evaluate_frontiers(model, X_train, X_test)
        return compare_frontiers(pop_train, pop_test)

    def test_composite_dominance_holds(self, comparison):
        """At least one dominance dimension must hold (risk, mean, or Sharpe)."""
        assert comparison["train_frontier_dominates_test"], (
            "No dominance dimension detected. "
            f"Mean diff: {comparison['mean_difference_train_minus_test']:.4f}, "
            f"Std diff:  {comparison['std_difference_train_minus_test']:.4f}, "
            f"Sharpe diff: {comparison['sharpe_difference_train_minus_test']:.4f}"
        )

    def test_risk_dominance_overfitting_signal(self, comparison):
        """Minimum-variance optimizer underestimates test risk (core overfitting).

        The optimizer minimises variance estimated from training data.  When the
        same weights are applied to test data the realised variance is higher,
        so test_std > train_std.  This is the definitive covariance-overfitting
        signal regardless of the direction of realised returns.
        """
        assert comparison["train_risk_dominates_test"], (
            "Risk dominance not observed: test portfolios should have higher "
            f"annualised std than training portfolios. "
            f"Avg train-test std diff: {comparison['std_difference_train_minus_test']:.6f}"
        )

    def test_comparison_has_required_fields(self, comparison):
        required_keys = [
            "train_ann_mean_min", "train_ann_mean_max",
            "test_ann_mean_min", "test_ann_mean_max",
            "mean_difference_train_minus_test",
            "std_difference_train_minus_test",
            "train_sharpe_mean", "test_sharpe_mean",
            "sharpe_difference_train_minus_test",
            "train_mean_dominates_test",
            "train_risk_dominates_test",
            "train_sharpe_dominates_test",
            "train_frontier_dominates_test",
            "qualitative_finding",
        ]
        for key in required_keys:
            assert key in comparison, f"Comparison missing key: {key}"

    def test_annualized_metrics_are_finite(self, comparison):
        metric_keys = [
            "train_ann_mean_min", "train_ann_mean_max",
            "test_ann_mean_min", "test_ann_mean_max",
            "train_ann_std_min", "train_ann_std_max",
            "test_ann_std_min", "test_ann_std_max",
            "train_sharpe_mean", "test_sharpe_mean",
        ]
        for key in metric_keys:
            val = comparison[key]
            assert np.isfinite(val), f"Non-finite value for {key}: {val}"


class TestEdgeCases:
    """Edge case tests for the efficient frontier module."""

    def test_small_synthetic_dataset(self, small_returns):
        """Frontier should work on a small synthetic dataset with AAPL column."""
        X = small_returns
        X_train, X_test = train_test_split(X, test_size=0.25, shuffle=False)
        model = build_model(list(X_train.columns))
        model = fit_model(model, X_train)
        pop_train, pop_test = evaluate_frontiers(model, X_train, X_test)
        assert len(pop_train) == EFFICIENT_FRONTIER_SIZE
        # AAPL constraint
        asset_names = list(pop_train[0].assets)
        aapl_idx = asset_names.index("AAPL")
        weights_matrix = np.array([p.weights for p in pop_train])
        assert np.all(weights_matrix[:, aapl_idx] <= AAPL_MAX_WEIGHT + 1e-6)
