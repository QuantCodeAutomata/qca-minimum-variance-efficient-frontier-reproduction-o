"""
Runner for Experiment 1 – Minimum-Variance Efficient Frontier Reproduction.

Usage:
    python exp/run_exp1.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.load_data import get_asset_returns, save_metadata
from src.exp1_efficient_frontier import run_experiment


def main() -> None:
    print("=" * 60)
    print("Experiment 1: Minimum-Variance Efficient Frontier")
    print("=" * 60)

    # Load data
    print("\n[1/3] Loading and splitting S&P 500 returns ...")
    X_train, X_test, metadata = get_asset_returns(test_size=0.2)
    save_metadata(metadata, "exp1_dataset_metadata.json")

    print(f"  Train shape: {X_train.shape}  ({metadata['n_train']} obs)")
    print(f"  Test shape:  {X_test.shape}  ({metadata['n_test']} obs)")
    print(f"  AAPL present: {metadata['aapl_present']}")
    print(f"  Split boundary: {metadata['split_boundary_date']}")

    # Run experiment
    print("\n[2/3] Fitting and evaluating efficient frontier ...")
    results = run_experiment(X_train, X_test)

    # Report
    print("\n[3/3] Results Summary")
    print("-" * 40)
    val = results["validation"]
    comp = results["comparison"]

    print(f"  Frontier size:         {val['n_portfolios']} (target: 100)")
    print(f"  Frontier size ok:      {val['frontier_size_ok']}")
    print(f"  AAPL max weight:       {val['aapl_max_weight_observed']:.4f} (cap: 0.20)")
    print(f"  AAPL constraint ok:    {val['aapl_constraint_ok']}")
    print(f"  Budget constraint ok:  {val['budget_constraint_ok']}")

    print(f"\n  Train ann. mean range: "
          f"[{comp['train_ann_mean_min']:.4f}, {comp['train_ann_mean_max']:.4f}]")
    print(f"  Test ann. mean range:  "
          f"[{comp['test_ann_mean_min']:.4f}, {comp['test_ann_mean_max']:.4f}]")
    print(f"  Train ann. std range:  "
          f"[{comp['train_ann_std_min']:.4f}, {comp['train_ann_std_max']:.4f}]")
    print(f"  Test ann. std range:   "
          f"[{comp['test_ann_std_min']:.4f}, {comp['test_ann_std_max']:.4f}]")
    print(f"  Avg (train − test) mean return: "
          f"{comp['mean_difference_train_minus_test']:.6f}")
    print(f"  Avg (train − test) std:         "
          f"{comp['std_difference_train_minus_test']:.6f}")
    print(f"  Train Sharpe (avg): {comp['train_sharpe_mean']:.4f}")
    print(f"  Test  Sharpe (avg): {comp['test_sharpe_mean']:.4f}")
    print(f"  Avg (train − test) Sharpe:      "
          f"{comp['sharpe_difference_train_minus_test']:.6f}")
    print(f"  Mean dominates:    {comp['train_mean_dominates_test']}")
    print(f"  Risk dominates:    {comp['train_risk_dominates_test']}")
    print(f"  Sharpe dominates:  {comp['train_sharpe_dominates_test']}")
    print(f"  Composite (any):   {comp['train_frontier_dominates_test']}")

    print(f"\n  Qualitative finding:")
    print(f"  {comp['qualitative_finding']}")

    print("\nExperiment 1 completed successfully.")


if __name__ == "__main__":
    main()
