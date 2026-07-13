# Minimum-Variance Efficient Frontier Reproduction

Reproducible implementation of minimum-variance efficient frontier experiments using
[skfolio](https://skfolio.org/) v0.6.0, covering four experiments that demonstrate
classical mean-risk optimization, factor-model priors, stacking walk-forward evaluation,
and a CPCV feasibility audit.

## Repository Structure

```
.
├── data/               # Data loading utilities
├── src/                # Core implementation modules
│   ├── exp1_efficient_frontier.py   # Exp 1: Min-variance efficient frontier
│   ├── exp2_factor_model.py         # Exp 2: Factor-model prior integration
│   ├── exp3_stacking.py             # Exp 3: Stacking walk-forward evaluation
│   └── exp4_cpcv_audit.py           # Exp 4: CPCV feasibility audit
├── exp/                # Experiment runner scripts
│   ├── run_exp1.py
│   ├── run_exp2.py
│   ├── run_exp3.py
│   └── run_exp4.py
├── tests/              # pytest test suite
│   ├── test_exp1.py
│   ├── test_exp2.py
│   ├── test_exp3.py
│   └── test_exp4.py
├── results/            # Experiment artifacts and RESULTS.md
└── README.md
```

## Experiments

### Exp 1 – Minimum-Variance Efficient Frontier
Reproduces the paper's minimum-variance efficient frontier using the bundled
skfolio S&P 500 dataset with:
- 80/20 chronological train/test split
- `efficient_frontier_size=100` portfolios
- `l2_coef=0.01` regularization
- `AAPL <= 0.20` weight constraint
- Validates that the train frontier dominates the test frontier (overfitting).

### Exp 2 – Factor-Model Prior Integration
Integrates a `FactorModel` prior with `LoadingMatrixRegression(Ridge(alpha=0.1))`
into a MeanRisk optimizer on the bundled S&P 500 + factor datasets.

### Exp 3 – Stacking Walk-Forward Evaluation
Combines `InverseVolatility`, `MeanRisk(CVaR)`, and `HierarchicalRiskParity` as
base estimators with `MeanRisk(CVaR)` as the final meta-estimator. Uses
`WalkForward(train_size=252, test_size=60)` and compares to `EqualWeighted` benchmark.

### Exp 4 – CPCV Feasibility Audit
Documents whether `CombinatorialPurgedCV` can be faithfully reproduced from the paper.
A formal non-reproducibility finding is produced if key parameters (k, p, purge/embargo)
cannot be recovered from official skfolio materials.

## Requirements

```
skfolio >= 0.6.0
scikit-learn
cvxpy
numpy
pandas
matplotlib
seaborn
pytest
```

## Usage

```bash
# Run individual experiments
python exp/run_exp1.py
python exp/run_exp2.py
python exp/run_exp3.py
python exp/run_exp4.py

# Run all tests
pytest tests/ -v
```

## Results

See [results/RESULTS.md](results/RESULTS.md) for a summary of experimental findings.
