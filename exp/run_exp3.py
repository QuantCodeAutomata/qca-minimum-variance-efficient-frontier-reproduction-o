"""
Runner for Experiment 3 – Stacking Walk-Forward Evaluation.

Usage:
    python exp/run_exp3.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.load_data import get_asset_returns, save_metadata
from src.exp3_stacking import TRAIN_WINDOW, TEST_WINDOW, run_experiment


def main() -> None:
    print("=" * 60)
    print("Experiment 3: Stacking Walk-Forward Evaluation")
    print("=" * 60)

    # Load data — walk-forward is applied to X_test per paper methodology
    print("\n[1/3] Loading and splitting S&P 500 returns ...")
    X_train, X_test, metadata = get_asset_returns(test_size=0.2)
    save_metadata(metadata, "exp3_dataset_metadata.json")

    print(f"  Full returns shape: ({metadata['n_obs_returns']},)")
    print(f"  X_train: {X_train.shape}, X_test: {X_test.shape}")
    print(
        f"  Walk-forward applied to X_test ({len(X_test)} obs) "
        f"with train={TRAIN_WINDOW}, test={TEST_WINDOW}"
    )

    if len(X_test) < TRAIN_WINDOW + TEST_WINDOW:
        print(
            f"\n  WARNING: X_test ({len(X_test)} obs) may be too short for "
            f"train={TRAIN_WINDOW}+test={TEST_WINDOW}={TRAIN_WINDOW+TEST_WINDOW}. "
            "Trying with full dataset instead..."
        )
        from skfolio.preprocessing import prices_to_returns
        from skfolio.datasets import load_sp500_dataset
        prices = load_sp500_dataset()
        X_full = prices_to_returns(prices)
        X_for_wf = X_full
    else:
        X_for_wf = X_test

    # Run experiment
    print("\n[2/3] Running stacking walk-forward evaluation ...")
    results = run_experiment(X_for_wf)

    # Report
    print("\n[3/3] Results Summary")
    print("-" * 40)
    wf_val = results["walk_forward_validation"]
    stk = results["stacking_metrics"]
    bm = results["benchmark_metrics"]

    print(f"  Walk-forward folds:      {wf_val['n_folds']}")
    print(f"  Chronology preserved:    {wf_val['chronology_preserved']}")
    print(f"  No test overlap:         {wf_val['no_test_overlap']}")
    print(f"  All test windows = 60:   {wf_val['all_test_size_60']}")

    print(f"\n  Stacking Sharpe:         {stk['annualized_sharpe_ratio']:.4f}")
    print(f"  Stacking Ann. Mean:      {stk['annualized_mean']:.4f}")
    print(f"  Stacking Ann. Std:       {stk['annualized_std']:.4f}")
    print(f"  Stacking Max Drawdown:   {stk['max_drawdown']:.4f}")

    print(f"\n  Benchmark Sharpe:        {bm['annualized_sharpe_ratio']:.4f}")
    print(f"  Benchmark Ann. Mean:     {bm['annualized_mean']:.4f}")
    print(f"  Benchmark Ann. Std:      {bm['annualized_std']:.4f}")
    print(f"  Benchmark Max Drawdown:  {bm['max_drawdown']:.4f}")

    print("\n  Population Summary:")
    print(results["summary"].to_string())

    print("\nExperiment 3 completed successfully.")


if __name__ == "__main__":
    main()
