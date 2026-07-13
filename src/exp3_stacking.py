"""
Experiment 3 – Stacking Portfolio Optimization with Walk-Forward Evaluation.

Reproduces the paper's stacking optimization workflow using:
- Time-aware walk-forward cross-validation: train=252, test=60
- Base estimators: InverseVolatility, MeanRisk(CVaR), HierarchicalRiskParity
- Final meta-estimator: MeanRisk(CVaR)
- Comparison against EqualWeighted benchmark
- skfolio Population-based summary comparison

Per paper methodology, walk-forward evaluation is applied to the X_test portion
of the data (following the prior 80/20 chronological split).

# Using skfolio StackingOptimization, WalkForward, cross_val_predict — Context7 confirmed
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Using skfolio — Context7 confirmed
from skfolio import Population, RiskMeasure
from skfolio.model_selection import WalkForward, cross_val_predict
from skfolio.optimization import (
    EqualWeighted,
    HierarchicalRiskParity,
    InverseVolatility,
    MeanRisk,
    ObjectiveFunction,
    StackingOptimization,
)

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)


# Walk-forward window sizes as specified in the paper
TRAIN_WINDOW: int = 252
TEST_WINDOW: int = 60
CVAR_RISK = RiskMeasure.CVAR


def build_stacking_model() -> StackingOptimization:
    """Build the stacking model with three base estimators and one final estimator.

    Base estimators (exactly as named in the paper):
    1. InverseVolatility
    2. MeanRisk with CVaR risk measure
    3. HierarchicalRiskParity (HRP)

    Final meta-estimator:
    - MeanRisk with CVaR risk measure

    Returns
    -------
    StackingOptimization
        Configured stacking portfolio optimizer.
    """
    # Base estimators as specified in the paper
    # Using skfolio InverseVolatility — Context7 confirmed
    inv_vol = InverseVolatility()

    # Using skfolio MeanRisk with CVaR — Context7 confirmed
    meanrisk_cvar = MeanRisk(
        risk_measure=CVAR_RISK,
        objective_function=ObjectiveFunction.MINIMIZE_RISK,
    )

    # Using skfolio HierarchicalRiskParity — Context7 confirmed
    hrp = HierarchicalRiskParity()

    # Final meta-estimator
    final_estimator = MeanRisk(
        risk_measure=CVAR_RISK,
        objective_function=ObjectiveFunction.MINIMIZE_RISK,
    )

    # Using skfolio StackingOptimization — Context7 confirmed
    model = StackingOptimization(
        estimators=[
            ("inv_vol", inv_vol),
            ("meanrisk_cvar", meanrisk_cvar),
            ("hrp", hrp),
        ],
        final_estimator=final_estimator,
        portfolio_params=dict(name="Stacking"),
    )
    return model


def build_benchmark() -> EqualWeighted:
    """Build the EqualWeighted benchmark portfolio.

    Returns
    -------
    EqualWeighted
        Equal-weight portfolio estimator.
    """
    # Using skfolio EqualWeighted — Context7 confirmed
    benchmark = EqualWeighted(portfolio_params=dict(name="EqualWeighted"))
    return benchmark


def build_walk_forward_cv(
    train_size: int = TRAIN_WINDOW,
    test_size: int = TEST_WINDOW,
) -> WalkForward:
    """Build the WalkForward cross-validator with the paper's window sizes.

    Parameters
    ----------
    train_size : int
        Number of observations in each training window. Must be 252.
    test_size : int
        Number of observations in each test window. Must be 60.

    Returns
    -------
    WalkForward
        Walk-forward cross-validator preserving chronological order.
    """
    assert train_size == TRAIN_WINDOW, f"train_size must be {TRAIN_WINDOW}"
    assert test_size == TEST_WINDOW, f"test_size must be {TEST_WINDOW}"

    # Using skfolio WalkForward — Context7 confirmed
    cv = WalkForward(train_size=train_size, test_size=test_size)
    return cv


def run_walk_forward_evaluation(
    model: StackingOptimization,
    benchmark: EqualWeighted,
    X: pd.DataFrame,
    cv: WalkForward,
) -> Tuple[object, object, int]:
    """Run walk-forward cross-validation for both stacking model and benchmark.

    Parameters
    ----------
    model : StackingOptimization
        Configured stacking portfolio optimizer.
    benchmark : EqualWeighted
        Equal-weight benchmark.
    X : pd.DataFrame
        Return matrix (X_test subset from 80/20 split).
    cv : WalkForward
        Walk-forward cross-validator.

    Returns
    -------
    pred_stacking : Population or Portfolio
        Out-of-sample predictions for stacking model.
    pred_benchmark : Population or Portfolio
        Out-of-sample predictions for EqualWeighted benchmark.
    n_folds : int
        Number of walk-forward folds used.
    """
    n_folds = cv.get_n_splits(X)
    print(f"Walk-forward cross-validation: {n_folds} folds")
    print(f"  train_size={TRAIN_WINDOW}, test_size={TEST_WINDOW}")

    # Using skfolio cross_val_predict — Context7 confirmed
    pred_stacking = cross_val_predict(model, X, cv=cv)
    pred_stacking.name = "Stacking"

    pred_benchmark = cross_val_predict(benchmark, X, cv=cv)
    pred_benchmark.name = "EqualWeighted"

    return pred_stacking, pred_benchmark, n_folds


def validate_walk_forward(
    cv: WalkForward,
    X: pd.DataFrame,
) -> Dict:
    """Validate walk-forward splitter chronology and window sizes.

    Parameters
    ----------
    cv : WalkForward
        Walk-forward cross-validator.
    X : pd.DataFrame
        Return matrix.

    Returns
    -------
    dict
        Validation results for fold boundaries and window sizes.
    """
    fold_boundaries = []
    for train_idx, test_idx in cv.split(X):
        fold_boundaries.append({
            "train_start": int(train_idx[0]),
            "train_end": int(train_idx[-1]),
            "test_start": int(test_idx[0]),
            "test_end": int(test_idx[-1]),
            "train_len": len(train_idx),
            "test_len": len(test_idx),
        })

    # Validate all folds
    train_sizes = [f["train_len"] for f in fold_boundaries]
    test_sizes = [f["test_len"] for f in fold_boundaries]

    # Validate chronology: each fold's test must come after its train
    chronology_ok = all(
        f["train_end"] < f["test_start"] for f in fold_boundaries
    )

    # Validate no overlap between consecutive folds' test windows
    test_starts = [f["test_start"] for f in fold_boundaries]
    test_ends = [f["test_end"] for f in fold_boundaries]
    no_test_overlap = all(
        test_starts[i] > test_ends[i - 1]
        for i in range(1, len(test_starts))
    )

    return {
        "n_folds": len(fold_boundaries),
        "train_size_specified": TRAIN_WINDOW,
        "test_size_specified": TEST_WINDOW,
        "min_train_size": min(train_sizes),
        "max_train_size": max(train_sizes),
        "all_test_size_60": all(s == TEST_WINDOW for s in test_sizes),
        "chronology_preserved": chronology_ok,
        "no_test_overlap": no_test_overlap,
        "all_validations_passed": chronology_ok and no_test_overlap,
    }


def summarize_comparison(
    pred_stacking: object,
    pred_benchmark: object,
) -> pd.DataFrame:
    """Summarize and compare stacking vs benchmark portfolio populations.

    Parameters
    ----------
    pred_stacking : Portfolio
        Out-of-sample stacking portfolio.
    pred_benchmark : Portfolio
        Out-of-sample benchmark portfolio.

    Returns
    -------
    pd.DataFrame
        Population summary table.
    """
    # Using skfolio Population.summary() — Context7 confirmed
    population = Population([pred_stacking, pred_benchmark])
    summary = population.summary()
    return summary


def plot_cumulative_returns(
    pred_stacking: object,
    pred_benchmark: object,
    save_path: Path | None = None,
) -> None:
    """Plot cumulative returns for stacking model and benchmark.

    Parameters
    ----------
    pred_stacking : Portfolio
        Stacking model out-of-sample portfolio.
    pred_benchmark : Portfolio
        Equal-weight benchmark portfolio.
    save_path : Path, optional
        File path to save the figure.
    """
    if save_path is None:
        save_path = RESULTS_DIR / "exp3_cumulative_returns.png"

    population = Population([pred_stacking, pred_benchmark])

    fig, ax = plt.subplots(figsize=(12, 6))

    # Extract cumulative returns
    for portfolio, color, label in [
        (pred_stacking, "steelblue", "Stacking (CVaR meta)"),
        (pred_benchmark, "darkorange", "Equal-Weighted Benchmark"),
    ]:
        returns = np.array(portfolio.returns)
        cumulative = np.cumprod(1 + returns)
        ax.plot(cumulative, color=color, linewidth=1.5, label=label)

    ax.axhline(1.0, color="black", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.set_xlabel("Walk-Forward Observation", fontsize=12)
    ax.set_ylabel("Cumulative Wealth (starting from 1)", fontsize=12)
    ax.set_title(
        "Stacking Model vs Equal-Weighted Benchmark\n"
        f"Walk-Forward CV: train={TRAIN_WINDOW}, test={TEST_WINDOW}",
        fontsize=13,
    )
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Cumulative returns plot saved to {save_path}")


def run_experiment(X_test: pd.DataFrame) -> Dict:
    """Run Experiment 3 end-to-end.

    Parameters
    ----------
    X_test : pd.DataFrame
        Test asset returns from the 80/20 chronological split.
        Walk-forward evaluation is applied to this subset per paper methodology.

    Returns
    -------
    dict
        All experiment outputs including comparison summary.
    """
    # Build components
    model = build_stacking_model()
    benchmark = build_benchmark()
    cv = build_walk_forward_cv(TRAIN_WINDOW, TEST_WINDOW)

    # Validate walk-forward structure
    wf_validation = validate_walk_forward(cv, X_test)

    # Run walk-forward cross-validation
    pred_stacking, pred_benchmark, n_folds = run_walk_forward_evaluation(
        model, benchmark, X_test, cv
    )

    # Summarize comparison
    summary = summarize_comparison(pred_stacking, pred_benchmark)

    # Save outputs
    summary.to_csv(RESULTS_DIR / "exp3_population_summary.csv")

    # Plot
    plot_cumulative_returns(pred_stacking, pred_benchmark)

    # Build scalar metrics for JSON output
    def _safe_float(val: object) -> float:
        try:
            return float(val)
        except Exception:
            return float("nan")

    stacking_metrics = {
        "annualized_sharpe_ratio": _safe_float(
            pred_stacking.annualized_sharpe_ratio
        ),
        "annualized_mean": _safe_float(pred_stacking.annualized_mean),
        "annualized_std": _safe_float(
            pred_stacking.annualized_standard_deviation
        ),
        "max_drawdown": _safe_float(pred_stacking.max_drawdown),
    }
    benchmark_metrics = {
        "annualized_sharpe_ratio": _safe_float(
            pred_benchmark.annualized_sharpe_ratio
        ),
        "annualized_mean": _safe_float(pred_benchmark.annualized_mean),
        "annualized_std": _safe_float(
            pred_benchmark.annualized_standard_deviation
        ),
        "max_drawdown": _safe_float(pred_benchmark.max_drawdown),
    }

    config = {
        "experiment": "exp3_stacking_walk_forward",
        "base_estimators": ["InverseVolatility", "MeanRisk(CVaR)", "HierarchicalRiskParity"],
        "final_estimator": "MeanRisk(CVaR)",
        "benchmark": "EqualWeighted",
        "walk_forward_train_size": TRAIN_WINDOW,
        "walk_forward_test_size": TEST_WINDOW,
        "n_folds_produced": n_folds,
        "sample_used": "X_test (80/20 split test portion)",
        "n_observations": len(X_test),
    }

    results_data = {
        "config": config,
        "walk_forward_validation": wf_validation,
        "stacking_metrics": stacking_metrics,
        "benchmark_metrics": benchmark_metrics,
    }

    with open(RESULTS_DIR / "exp3_config.json", "w") as f:
        json.dump(config, f, indent=2)

    with open(RESULTS_DIR / "exp3_results.json", "w") as f:
        json.dump(results_data, f, indent=2, default=str)

    return {
        "model": model,
        "benchmark": benchmark,
        "pred_stacking": pred_stacking,
        "pred_benchmark": pred_benchmark,
        "summary": summary,
        "walk_forward_validation": wf_validation,
        "stacking_metrics": stacking_metrics,
        "benchmark_metrics": benchmark_metrics,
        "config": config,
    }
