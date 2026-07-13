"""
Experiment 2 – Factor-Model Prior Integration in MeanRisk Optimization.

Reproduces the paper's factor-model prior example by:
- Loading bundled asset and factor price datasets
- Converting both to aligned returns using skfolio preprocessing
- Fitting a MeanRisk optimizer with a FactorModel prior using
  LoadingMatrixRegression with Ridge(alpha=0.1)
- Validating seamless integration of prior estimators into the
  convex optimization workflow

# Using skfolio FactorModel, LoadingMatrixRegression, MeanRisk — Context7 confirmed
# Using sklearn Ridge — Context7 confirmed
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

# Using skfolio — Context7 confirmed
from skfolio import RiskMeasure
from skfolio.optimization import MeanRisk, ObjectiveFunction
from skfolio.prior import FactorModel, LoadingMatrixRegression

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)


# Experiment-level constants (exactly as described in the paper)
RIDGE_ALPHA: float = 0.1
L2_COEF: float = 0.01
AAPL_MAX_WEIGHT: float = 0.20
RISK_MEASURE = RiskMeasure.VARIANCE
OBJECTIVE = ObjectiveFunction.MINIMIZE_RISK


def build_factor_model_prior(ridge_alpha: float = RIDGE_ALPHA) -> FactorModel:
    """Build a FactorModel prior with Ridge loading-matrix estimator.

    Parameters
    ----------
    ridge_alpha : float, optional
        Ridge regularization parameter. Must be exactly 0.1 per the paper.

    Returns
    -------
    FactorModel
        Configured FactorModel prior estimator.
    """
    # sklearn Ridge with alpha=0.1 as loading matrix estimator
    # Using sklearn Ridge — Context7 confirmed
    ridge = Ridge(alpha=ridge_alpha)

    # Using skfolio LoadingMatrixRegression — Context7 confirmed
    loading_estimator = LoadingMatrixRegression(linear_regressor=ridge)

    # Using skfolio FactorModel — Context7 confirmed
    factor_prior = FactorModel(loading_matrix_estimator=loading_estimator)
    return factor_prior


def build_model(
    asset_names: list[str],
    factor_prior: FactorModel,
) -> MeanRisk:
    """Build the MeanRisk optimizer with FactorModel prior.

    Parameters
    ----------
    asset_names : list[str]
        Asset names in return matrix to validate AAPL presence.
    factor_prior : FactorModel
        Configured FactorModel prior estimator to attach.

    Returns
    -------
    MeanRisk
        Configured but unfitted MeanRisk estimator with factor prior.

    Raises
    ------
    ValueError
        If AAPL is not found in the asset names.
    """
    if "AAPL" not in asset_names:
        raise ValueError(f"AAPL not found. Available: {asset_names}")

    # Using MeanRisk with prior_estimator and linear_constraints — Context7 confirmed
    model = MeanRisk(
        objective_function=OBJECTIVE,
        risk_measure=RISK_MEASURE,
        l2_coef=L2_COEF,
        linear_constraints=[f"AAPL <= {AAPL_MAX_WEIGHT}"],
        prior_estimator=factor_prior,
        portfolio_params=dict(name="Factor-MeanRisk"),
    )
    return model


def fit_model(
    model: MeanRisk,
    X_train: pd.DataFrame,
    y_train: pd.DataFrame,
) -> MeanRisk:
    """Fit the MeanRisk model with factor data on training data.

    Parameters
    ----------
    model : MeanRisk
        Configured MeanRisk estimator.
    X_train : pd.DataFrame
        Training asset returns.
    y_train : pd.DataFrame
        Training factor returns (supervised factor input).

    Returns
    -------
    MeanRisk
        Fitted MeanRisk estimator.
    """
    # skfolio fit signature accepts (X, y) for supervised factor inputs
    model.fit(X_train, y_train)
    return model


def extract_prior_outputs(model: MeanRisk) -> Dict:
    """Extract fitted prior-related outputs from the model if exposed.

    Parameters
    ----------
    model : MeanRisk
        Fitted MeanRisk estimator.

    Returns
    -------
    dict
        Prior-related fitted attributes (factor loadings, means, covariance).
    """
    outputs: Dict = {}

    # Access fitted prior estimator
    prior = getattr(model, "prior_estimator_", None)
    if prior is None:
        prior = model.prior_estimator

    # Extract prior model attributes if available
    prior_model = getattr(prior, "prior_model_", None)
    if prior_model is not None:
        mu = getattr(prior_model, "mu", None)
        covariance = getattr(prior_model, "covariance", None)
        if mu is not None:
            outputs["prior_mu_mean"] = float(np.mean(mu))
            outputs["prior_mu_std"] = float(np.std(mu))
        if covariance is not None:
            outputs["prior_covariance_trace"] = float(np.trace(covariance))
            outputs["prior_covariance_det_sign"] = int(
                np.sign(np.linalg.det(covariance))
            )

    # Extract loading matrix from the fitted loading matrix estimator
    loading_estimator = getattr(prior, "loading_matrix_estimator_", None)
    if loading_estimator is None:
        loading_estimator = getattr(prior, "loading_matrix_estimator", None)
    if loading_estimator is not None:
        loading_matrix = getattr(loading_estimator, "loading_matrix_", None)
        if loading_matrix is not None:
            outputs["loading_matrix_shape"] = list(loading_matrix.shape)
            outputs["loading_matrix_mean_abs"] = float(
                np.abs(loading_matrix).mean()
            )
            # Save loading matrix as CSV
            if hasattr(loading_matrix, "to_csv"):
                loading_matrix.to_csv(RESULTS_DIR / "exp2_loading_matrix.csv")
            else:
                pd.DataFrame(loading_matrix).to_csv(
                    RESULTS_DIR / "exp2_loading_matrix.csv"
                )

    outputs["weights"] = model.weights_.tolist() if model.weights_ is not None else []
    outputs["n_weights"] = len(model.weights_) if model.weights_ is not None else 0
    return outputs


def validate_model(
    model: MeanRisk,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
) -> Dict:
    """Validate that optimization completed and constraints are satisfied.

    Parameters
    ----------
    model : MeanRisk
        Fitted MeanRisk estimator.
    X_train : pd.DataFrame
        Training returns.
    X_test : pd.DataFrame
        Test returns.

    Returns
    -------
    dict
        Validation summary.
    """
    weights = model.weights_
    asset_names = list(X_train.columns)

    aapl_idx = asset_names.index("AAPL")
    aapl_weight = float(weights[aapl_idx])
    aapl_constraint_ok = aapl_weight <= AAPL_MAX_WEIGHT + 1e-6

    budget_sum = float(weights.sum())
    budget_ok = abs(budget_sum - 1.0) < 1e-4

    # Evaluate on train and test
    portfolio_train = model.predict(X_train)
    portfolio_test = model.predict(X_test)

    validation = {
        "optimization_successful": True,
        "n_weights": len(weights),
        "aapl_weight": aapl_weight,
        "aapl_constraint_ok": aapl_constraint_ok,
        "budget_sum": budget_sum,
        "budget_constraint_ok": budget_ok,
        "ridge_alpha_used": RIDGE_ALPHA,
        "l2_coef_used": L2_COEF,
        "train_annualized_sharpe": float(portfolio_train.annualized_sharpe_ratio),
        "test_annualized_sharpe": float(portfolio_test.annualized_sharpe_ratio),
        "train_annualized_mean": float(portfolio_train.annualized_mean),
        "test_annualized_mean": float(portfolio_test.annualized_mean),
        "train_annualized_std": float(
            portfolio_train.annualized_standard_deviation
        ),
        "test_annualized_std": float(
            portfolio_test.annualized_standard_deviation
        ),
        "all_validations_passed": aapl_constraint_ok and budget_ok,
    }
    return validation


def plot_weights(
    model: MeanRisk,
    asset_names: list[str],
    save_path: Path | None = None,
) -> None:
    """Plot the fitted portfolio weights as a bar chart.

    Parameters
    ----------
    model : MeanRisk
        Fitted model with weights_.
    asset_names : list[str]
        Asset names for axis labels.
    save_path : Path, optional
        File path for saving the figure.
    """
    if save_path is None:
        save_path = RESULTS_DIR / "exp2_factor_model_weights.png"

    weights = model.weights_
    fig, ax = plt.subplots(figsize=(12, 5))
    colors = ["steelblue" if w >= 0 else "firebrick" for w in weights]
    ax.bar(asset_names, weights, color=colors, edgecolor="black", linewidth=0.5)
    ax.axhline(
        AAPL_MAX_WEIGHT, color="red", linestyle="--", linewidth=1.5,
        label=f"AAPL cap ({AAPL_MAX_WEIGHT:.0%})"
    )
    ax.set_xlabel("Asset", fontsize=12)
    ax.set_ylabel("Weight", fontsize=12)
    ax.set_title(
        f"Factor-Model Prior MeanRisk Portfolio Weights\n"
        f"(Ridge α={RIDGE_ALPHA}, L2={L2_COEF}, AAPL≤{AAPL_MAX_WEIGHT})",
        fontsize=13,
    )
    ax.legend(fontsize=10)
    ax.tick_params(axis="x", rotation=45)
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Weights plot saved to {save_path}")


def run_experiment(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.DataFrame,
    y_test: pd.DataFrame,
) -> Dict:
    """Run Experiment 2 end-to-end.

    Parameters
    ----------
    X_train : pd.DataFrame
        Training asset returns.
    X_test : pd.DataFrame
        Test asset returns.
    y_train : pd.DataFrame
        Training factor returns.
    y_test : pd.DataFrame
        Test factor returns.

    Returns
    -------
    dict
        All experiment outputs.
    """
    asset_names = list(X_train.columns)

    # Build factor model prior and optimizer
    factor_prior = build_factor_model_prior(RIDGE_ALPHA)
    model = build_model(asset_names, factor_prior)

    # Fit with both asset and factor returns
    model = fit_model(model, X_train, y_train)

    # Validate constraints and performance
    validation = validate_model(model, X_train, X_test)
    assert validation["all_validations_passed"], f"Validation failed: {validation}"

    # Extract prior-related outputs
    prior_outputs = extract_prior_outputs(model)

    # Plot weights
    plot_weights(model, asset_names)

    # Save outputs
    weights_df = pd.DataFrame(
        {"asset": asset_names, "weight": model.weights_}
    )
    weights_df.to_csv(RESULTS_DIR / "exp2_weights.csv", index=False)

    # Save config
    config = {
        "experiment": "exp2_factor_model_prior",
        "risk_measure": "VARIANCE",
        "objective_function": "MINIMIZE_RISK",
        "ridge_alpha": RIDGE_ALPHA,
        "l2_coef": L2_COEF,
        "aapl_max_weight": AAPL_MAX_WEIGHT,
        "loading_matrix_estimator": "LoadingMatrixRegression(Ridge(alpha=0.1))",
        "prior_estimator": "FactorModel",
        "train_size": len(X_train),
        "test_size_obs": len(X_test),
        "n_assets": X_train.shape[1],
        "n_factors": y_train.shape[1],
    }
    with open(RESULTS_DIR / "exp2_config.json", "w") as f:
        json.dump(config, f, indent=2)

    results_summary = {**validation, **prior_outputs}
    with open(RESULTS_DIR / "exp2_results.json", "w") as f:
        json.dump(results_summary, f, indent=2, default=str)

    return {
        "model": model,
        "validation": validation,
        "prior_outputs": prior_outputs,
        "config": config,
    }
