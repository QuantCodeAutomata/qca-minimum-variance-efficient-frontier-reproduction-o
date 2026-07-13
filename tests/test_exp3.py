"""
Tests for Experiment 3 – Stacking Walk-Forward Evaluation.

Verifies:
- Walk-forward splitter uses exactly 252/60 windows
- Chronological order preserved with no data leakage
- Stacking model has correct base and final estimators
- EqualWeighted benchmark evaluated on identical folds
- Population summary is produced
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.exp3_stacking import (
    CVAR_RISK,
    TEST_WINDOW,
    TRAIN_WINDOW,
    build_benchmark,
    build_stacking_model,
    build_walk_forward_cv,
    summarize_comparison,
    validate_walk_forward,
)
from skfolio import RiskMeasure
from skfolio.optimization import (
    EqualWeighted,
    HierarchicalRiskParity,
    InverseVolatility,
    MeanRisk,
    StackingOptimization,
)
from skfolio.model_selection import WalkForward


class TestConstants:
    """Verify paper-mandated constants."""

    def test_train_window_is_252(self):
        assert TRAIN_WINDOW == 252, f"Train window must be 252, got {TRAIN_WINDOW}"

    def test_test_window_is_60(self):
        assert TEST_WINDOW == 60, f"Test window must be 60, got {TEST_WINDOW}"

    def test_risk_measure_is_cvar(self):
        assert CVAR_RISK == RiskMeasure.CVAR


class TestStackingModel:
    """Tests for the stacking model structure."""

    def test_build_stacking_returns_stacking_optimization(self):
        model = build_stacking_model()
        assert isinstance(model, StackingOptimization)

    def test_stacking_has_three_base_estimators(self):
        model = build_stacking_model()
        assert len(model.estimators) == 3, (
            f"Expected 3 base estimators, got {len(model.estimators)}"
        )

    def test_base_estimator_types(self):
        model = build_stacking_model()
        estimator_classes = {type(est) for _, est in model.estimators}
        assert InverseVolatility in estimator_classes, (
            "InverseVolatility must be a base estimator"
        )
        assert MeanRisk in estimator_classes, (
            "MeanRisk must be a base estimator"
        )
        assert HierarchicalRiskParity in estimator_classes, (
            "HierarchicalRiskParity must be a base estimator"
        )

    def test_base_estimator_names(self):
        model = build_stacking_model()
        names = [name for name, _ in model.estimators]
        assert "inv_vol" in names
        assert "meanrisk_cvar" in names
        assert "hrp" in names

    def test_meanrisk_base_uses_cvar(self):
        model = build_stacking_model()
        meanrisk_base = next(
            est for name, est in model.estimators if name == "meanrisk_cvar"
        )
        assert meanrisk_base.risk_measure == CVAR_RISK, (
            "MeanRisk base estimator must use CVaR"
        )

    def test_final_estimator_is_meanrisk_cvar(self):
        model = build_stacking_model()
        final = model.final_estimator
        assert isinstance(final, MeanRisk), "Final estimator must be MeanRisk"
        assert final.risk_measure == CVAR_RISK, (
            "Final estimator MeanRisk must use CVaR"
        )


class TestBenchmark:
    """Tests for the EqualWeighted benchmark."""

    def test_benchmark_is_equal_weighted(self):
        benchmark = build_benchmark()
        assert isinstance(benchmark, EqualWeighted)


class TestWalkForwardSplitter:
    """Tests for the WalkForward cross-validator."""

    def test_build_walk_forward_returns_walk_forward(self):
        cv = build_walk_forward_cv(TRAIN_WINDOW, TEST_WINDOW)
        assert isinstance(cv, WalkForward)

    def test_wrong_train_size_raises(self):
        with pytest.raises(AssertionError):
            build_walk_forward_cv(200, TEST_WINDOW)

    def test_wrong_test_size_raises(self):
        with pytest.raises(AssertionError):
            build_walk_forward_cv(TRAIN_WINDOW, 30)

    def test_walk_forward_chronology(self, sp500_returns):
        X_train, X_test, _ = sp500_returns
        # Use full dataset since X_test alone may be too small
        from skfolio.preprocessing import prices_to_returns
        from skfolio.datasets import load_sp500_dataset
        prices = load_sp500_dataset()
        X = prices_to_returns(prices)

        cv = build_walk_forward_cv(TRAIN_WINDOW, TEST_WINDOW)
        validation = validate_walk_forward(cv, X)
        assert validation["chronology_preserved"], (
            "Walk-forward must preserve chronological order"
        )

    def test_walk_forward_no_test_overlap(self, sp500_returns):
        from skfolio.preprocessing import prices_to_returns
        from skfolio.datasets import load_sp500_dataset
        prices = load_sp500_dataset()
        X = prices_to_returns(prices)

        cv = build_walk_forward_cv(TRAIN_WINDOW, TEST_WINDOW)
        validation = validate_walk_forward(cv, X)
        assert validation["no_test_overlap"], (
            "Walk-forward test windows must not overlap"
        )

    def test_all_test_windows_are_60(self, sp500_returns):
        from skfolio.preprocessing import prices_to_returns
        from skfolio.datasets import load_sp500_dataset
        prices = load_sp500_dataset()
        X = prices_to_returns(prices)

        cv = build_walk_forward_cv(TRAIN_WINDOW, TEST_WINDOW)
        validation = validate_walk_forward(cv, X)
        assert validation["all_test_size_60"], (
            "Every test fold must have exactly 60 observations"
        )

    def test_positive_number_of_folds(self, sp500_returns):
        from skfolio.preprocessing import prices_to_returns
        from skfolio.datasets import load_sp500_dataset
        prices = load_sp500_dataset()
        X = prices_to_returns(prices)

        cv = build_walk_forward_cv(TRAIN_WINDOW, TEST_WINDOW)
        validation = validate_walk_forward(cv, X)
        assert validation["n_folds"] > 0, "Must produce at least one walk-forward fold"


class TestCrossValPredict:
    """Integration test: run walk-forward eval and check population summary."""

    @pytest.fixture(scope="class")
    def wf_results(self, sp500_returns):
        """Run walk-forward on full dataset (fastest feasible path)."""
        from skfolio.preprocessing import prices_to_returns
        from skfolio.datasets import load_sp500_dataset
        from skfolio.model_selection import cross_val_predict

        prices = load_sp500_dataset()
        X = prices_to_returns(prices)

        model = build_stacking_model()
        benchmark = build_benchmark()
        cv = build_walk_forward_cv(TRAIN_WINDOW, TEST_WINDOW)

        pred_stacking = cross_val_predict(model, X, cv=cv)
        pred_benchmark = cross_val_predict(benchmark, X, cv=cv)
        return pred_stacking, pred_benchmark

    def test_stacking_prediction_has_returns(self, wf_results):
        pred_stacking, _ = wf_results
        returns = np.array(pred_stacking.returns)
        assert len(returns) > 0, "Stacking prediction must have non-empty returns"

    def test_benchmark_prediction_has_returns(self, wf_results):
        _, pred_benchmark = wf_results
        returns = np.array(pred_benchmark.returns)
        assert len(returns) > 0

    def test_stacking_and_benchmark_same_length(self, wf_results):
        pred_stacking, pred_benchmark = wf_results
        assert len(pred_stacking.returns) == len(pred_benchmark.returns), (
            "Stacking and benchmark must be evaluated over identical folds"
        )

    def test_summary_not_empty(self, wf_results):
        pred_stacking, pred_benchmark = wf_results
        summary = summarize_comparison(pred_stacking, pred_benchmark)
        assert summary is not None
        assert not summary.empty, "Population summary must not be empty"

    def test_annualized_metrics_finite(self, wf_results):
        pred_stacking, _ = wf_results
        assert np.isfinite(pred_stacking.annualized_sharpe_ratio), (
            "Stacking Sharpe ratio must be finite"
        )
        assert np.isfinite(pred_stacking.annualized_mean), (
            "Stacking annualized mean must be finite"
        )
