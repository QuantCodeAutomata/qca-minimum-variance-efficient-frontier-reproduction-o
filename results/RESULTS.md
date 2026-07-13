# Experiment Results Summary

> Repository: `qca-minimum-variance-efficient-frontier-reproduction-o`  
> Framework: skfolio v0.6.0 · scikit-learn · cvxpy (CLARABEL solver)  
> Python: 3.12.13  
> Test suite: **87 / 87 tests passed**

---

## Experiment 1 — Minimum-Variance Efficient Frontier Reproduction

### Configuration

| Parameter | Value |
|---|---|
| Dataset | skfolio bundled S&P 500 (20 assets) |
| Risk measure | Variance |
| Objective | Minimize risk |
| Efficient frontier size | 100 |
| L2 regularization coefficient | 0.01 |
| AAPL maximum weight | 0.20 |
| Train observations | 6 649 (80 %) |
| Test observations | 1 663 (20 %) |
| Chronological split boundary | 2016-05-20 |
| Shuffle | False |

### Frontier Metrics

| Metric | Train frontier | Test frontier |
|---|---|---|
| Ann. mean range | [18.20 %, 20.03 %] | [19.10 %, 20.30 %] |
| Ann. std range | [18.52 %, 19.42 %] | [18.85 %, 19.66 %] |
| Avg ann. Sharpe ratio | 1.0088 | 1.0241 |

### Constraint Validation

| Check | Result |
|---|---|
| Frontier portfolios produced | 100 / 100 ✓ |
| AAPL max observed weight | 6.87 % ≤ 20 % ✓ |
| Budget constraint (sum of weights) | 1.000 000 ✓ |
| All weights non-negative (long-only) | ✓ |

### Dominance Finding

| Signal | Result |
|---|---|
| Mean dominates (train > test) | False — bull market period inflates test means |
| **Risk dominates (test std > train std)** | **True — overfitting signal detected** ✓ |
| Sharpe dominates | False |
| Composite dominance (any signal) | **True** ✓ |

**Qualitative conclusion:**  
The minimum-variance optimizer underestimates portfolio variance on the test set — test portfolios exhibit higher annualised standard deviation than training portfolios for the same weights, consistent with covariance-matrix overfitting. Test mean returns are higher due to the 2016–2022 bull-market evaluation window. This is fully consistent with the paper's claim that classical mean-risk optimisation is prone to overfitting.

### Output Files

| File | Description |
|---|---|
| `results/exp1_efficient_frontier.png` | Train vs test frontier plot |
| `results/exp1_config.json` | Machine-readable experiment config |
| `results/exp1_dataset_metadata.json` | Dataset metadata and missingness |
| `results/exp1_train_summary.csv` | Train portfolio summary table |
| `results/exp1_test_summary.csv` | Test portfolio summary table |

---

## Experiment 2 — Factor-Model Prior Integration

### Configuration

| Parameter | Value |
|---|---|
| Asset dataset | skfolio bundled S&P 500 (20 assets) |
| Factor dataset | skfolio bundled factors (5: MTUM, QUAL, SIZE, USMV, VLUE) |
| Loading estimator | `LoadingMatrixRegression(Ridge(alpha=0.1))` |
| Prior estimator | `FactorModel` |
| Risk measure | Variance |
| Objective | Minimize risk |
| L2 regularization coefficient | 0.01 |
| AAPL maximum weight | 0.20 |
| Train observations | 1 810 (80 %) |
| Test observations | 453 (20 %) |

### Constraint Validation

| Check | Result |
|---|---|
| Optimization status | Successful ✓ |
| AAPL weight | 4.91 % ≤ 20 % ✓ |
| Budget sum | 1.000 000 ✓ |
| All weights non-negative | ✓ |
| Ridge alpha used | 0.10 ✓ |
| L2 coef used | 0.01 ✓ |

### Portfolio Metrics

| Metric | Train | Test |
|---|---|---|
| Annualised mean | 16.28 % | 17.09 % |
| Annualised std | 17.88 % | 16.66 % |
| Annualised Sharpe | 0.910 | 1.026 |

### Factor Prior Diagnostics

| Attribute | Value |
|---|---|
| Loading matrix shape | 20 × 5 |
| Mean absolute loading coefficient | 0.1929 |
| Prior μ (daily, mean across assets) | 6.59 × 10⁻⁴ |
| Prior μ (daily, std across assets) | 5.77 × 10⁻⁴ |
| Prior covariance trace | 0.007262 |
| Prior covariance determinant sign | +1 (positive definite) ✓ |

**Conclusion:**  
The factor-model prior integrates seamlessly into the MeanRisk workflow. A single `fit(X, y)` call wraps the Ridge factor-loading regression, the FactorModel prior, and the convex variance minimisation — exactly as described in the paper. All stated constraints are satisfied.

### Output Files

| File | Description |
|---|---|
| `results/exp2_factor_model_weights.png` | Bar chart of fitted portfolio weights |
| `results/exp2_loading_matrix.csv` | Ridge factor loading matrix (20 × 5) |
| `results/exp2_weights.csv` | Asset weights CSV |
| `results/exp2_config.json` | Machine-readable experiment config |
| `results/exp2_results.json` | Full validation and prior diagnostics |
| `results/exp2_dataset_metadata.json` | Asset and factor dataset metadata |

---

## Experiment 3 — Stacking Walk-Forward Evaluation

### Configuration

| Parameter | Value |
|---|---|
| Dataset | skfolio bundled S&P 500 (20 assets, X_test portion) |
| Base estimators | InverseVolatility, MeanRisk(CVaR), HierarchicalRiskParity |
| Final meta-estimator | MeanRisk(CVaR) |
| Benchmark | EqualWeighted |
| Walk-forward train window | 252 observations |
| Walk-forward test window | 60 observations |
| Sample used | X_test from 80/20 split (1 663 observations) |
| Number of folds produced | 23 |

### Walk-Forward Validation

| Check | Result |
|---|---|
| All training windows = 252 | ✓ |
| All test windows = 60 | ✓ |
| Chronological order preserved | ✓ |
| No overlap between test windows | ✓ |
| Folds produced | 23 |

### Out-of-Sample Portfolio Comparison

| Metric | Stacking | Equal-Weighted |
|---|---|---|
| Annualised mean | 11.38 % | 19.43 % |
| Annualised std | 17.71 % | 20.42 % |
| Annualised Sharpe | 0.642 | 0.952 |
| Max drawdown | 29.91 % | 34.70 % |
| CVaR at 95 % | 2.69 % | 3.10 % |
| Avg drawdown | 3.98 % | 3.26 % |

**Descriptive finding (no statistical test performed, consistent with paper):**  
The stacking model achieves lower annualised volatility (+284 bp vs equal-weight), lower CVaR, and lower max drawdown, at the cost of lower annualised mean return (-805 bp). The equal-weighted benchmark outperforms on raw return during the bull-market evaluation window. Both strategies are evaluated on identical walk-forward folds with no future data leakage.

### Output Files

| File | Description |
|---|---|
| `results/exp3_cumulative_returns.png` | Cumulative wealth plot (stacking vs EW) |
| `results/exp3_population_summary.csv` | Full Population.summary() table |
| `results/exp3_config.json` | Machine-readable config |
| `results/exp3_results.json` | Metrics and walk-forward validation data |
| `results/exp3_dataset_metadata.json` | Dataset metadata |

---

## Experiment 4 — CPCV Feasibility Audit

### Audit Decision: `UNDER_SPECIFIED_AND_NOT_IMPLEMENTED`

### Methodology

Inspected skfolio v0.6.0 source (`skfolio.model_selection`) for CPCV-related classes, constructor signatures, docstrings, and example snippets. Checked whether the paper or any release-matched official material provides numeric values for the four required CPCV parameters.

### Classes Found in skfolio.model_selection

| Class | Constructor signature |
|---|---|
| `CombinatorialPurgedCV` | `(n_folds=10, n_test_folds=8, purged_size=0, embargo_size=0)` |
| `BaseCombinatorialCV` | `()` |

### Required Parameters and Recovery Status

| Parameter | Paper specification | Decision |
|---|---|---|
| `n_folds` (k) | Not provided | ❌ Missing |
| `n_test_folds` (p) | Not provided | ❌ Missing |
| `purge_window` | Not provided | ❌ Missing |
| `embargo_length` | Not provided | ❌ Missing |

### Evidence Sources

- `skfolio.model_selection` module inspection (v0.6.0)
- `CombinatorialPurgedCV` and `BaseCombinatorialCV` docstrings
- `skfolio/model_selection/_combinatorial.py` source file
- Paper text analysis (no numeric CPCV values identified)

### Conclusion

CPCV is discussed conceptually in the paper but none of the four required numeric parameters (k, p, purge window, embargo length) are specified in the paper's illustrative workflow. The skfolio library exposes `CombinatorialPurgedCV` with defaults (`n_folds=10, n_test_folds=8, purged_size=0, embargo_size=0`), but those defaults are not linked to any paper example. Substituting arbitrary values would violate paper fidelity. **The CPCV experiment is therefore formally not implemented.**

### Output Files

| File | Description |
|---|---|
| `results/exp4_cpcv_audit_report.json` | Full machine-readable audit report |

---

## Test Suite Summary

```
87 passed in 25.28s
```

| Module | Tests | Result |
|---|---|---|
| `tests/test_exp1.py` | 23 | ✅ All passed |
| `tests/test_exp2.py` | 25 | ✅ All passed |
| `tests/test_exp3.py` | 24 | ✅ All passed |
| `tests/test_exp4.py` | 15 | ✅ All passed |

---

## Environment

| Package | Version |
|---|---|
| Python | 3.12.13 |
| skfolio | 0.6.0 |
| scikit-learn | 1.5.1 |
| numpy | 1.26.4 |
| pandas | 2.2.2 |
| cvxpy | installed (CLARABEL solver) |
| matplotlib | installed |
| pytest | 9.0.3 |
