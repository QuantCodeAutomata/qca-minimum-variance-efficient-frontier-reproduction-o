"""
Runner for Experiment 2 – Factor-Model Prior Integration.

Usage:
    python exp/run_exp2.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.load_data import get_asset_and_factor_returns, save_metadata
from src.exp2_factor_model import run_experiment


def main() -> None:
    print("=" * 60)
    print("Experiment 2: Factor-Model Prior Integration")
    print("=" * 60)

    # Load data
    print("\n[1/3] Loading and splitting S&P 500 + factor returns ...")
    X_train, X_test, y_train, y_test, metadata = get_asset_and_factor_returns(
        test_size=0.2
    )
    save_metadata(metadata, "exp2_dataset_metadata.json")

    print(f"  Asset train shape:  {X_train.shape}")
    print(f"  Asset test shape:   {X_test.shape}")
    print(f"  Factor train shape: {y_train.shape}")
    print(f"  Factor test shape:  {y_test.shape}")
    print(f"  Factor names: {list(y_train.columns)}")
    print(f"  AAPL present: {metadata['aapl_present']}")

    # Run experiment
    print("\n[2/3] Fitting factor-model prior MeanRisk optimizer ...")
    results = run_experiment(X_train, X_test, y_train, y_test)

    # Report
    print("\n[3/3] Results Summary")
    print("-" * 40)
    val = results["validation"]
    prior = results["prior_outputs"]

    print(f"  Optimization successful: {val['optimization_successful']}")
    print(f"  AAPL weight:             {val['aapl_weight']:.6f} (cap: 0.20)")
    print(f"  AAPL constraint ok:      {val['aapl_constraint_ok']}")
    print(f"  Budget sum:              {val['budget_sum']:.6f}")
    print(f"  Budget constraint ok:    {val['budget_constraint_ok']}")
    print(f"  Ridge alpha used:        {val['ridge_alpha_used']}")
    print(f"  L2 coef used:            {val['l2_coef_used']}")

    print(f"\n  Train Sharpe:            {val['train_annualized_sharpe']:.4f}")
    print(f"  Test Sharpe:             {val['test_annualized_sharpe']:.4f}")
    print(f"  Train ann. mean:         {val['train_annualized_mean']:.6f}")
    print(f"  Test ann. mean:          {val['test_annualized_mean']:.6f}")

    if "loading_matrix_shape" in prior:
        print(f"\n  Loading matrix shape:    {prior['loading_matrix_shape']}")
        print(f"  Mean abs loading coeff:  {prior['loading_matrix_mean_abs']:.6f}")
    if "prior_mu_mean" in prior:
        print(f"  Prior mu mean:           {prior['prior_mu_mean']:.6f}")
        print(f"  Prior mu std:            {prior['prior_mu_std']:.6f}")
    if "prior_covariance_trace" in prior:
        print(f"  Prior cov trace:         {prior['prior_covariance_trace']:.6f}")

    print("\nExperiment 2 completed successfully.")


if __name__ == "__main__":
    main()
