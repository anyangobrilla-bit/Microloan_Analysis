# Microloan transaction data analysis

One month of simulated borrower data from a Kenyan microloan provider: 200,000 borrowers and 500 features. Twenty features are behaviour drivers (six-month repayment rate, days late on the last loan, share of M-Pesa spending on betting paybills, Fuliza overdraft days, loan-to-inflow ratio, account age and others), 400 are daily and weekly snapshots of those drivers with noise, and 80 are unrelated fields. 20.9% of borrowers default.

`microloan_analysis.py` trains the same logistic regression on each version of the data, with a quarter of borrowers held out, and records memory, training time, accuracy and AUC:

1. all 500 features;
2. the top 10 features by ANOVA F-score (`SelectKBest`);
3. the top 10 after skipping any feature correlated above 0.7 with one already chosen;
4. PCA with 10 and with 50 components.

```bash
pip install -r requirements.txt
python microloan_analysis.py            # N_ROWS=20000 for a quick run
```

## Results

| Version | Columns | Memory | AUC | Accuracy |
| --- | --- | --- | --- | --- |
| All 500 features | 500 | 400 MB | 0.889 | 86.4% |
| Top 10 features | 10 | 8 MB | 0.752 | 81.0% |
| Top 10, near-duplicates removed | 10 | 8 MB | 0.890 | 86.5% |
| PCA, 10 components (29.0% of variance) | 10 | 8 MB | 0.785 | 82.3% |
| PCA, 50 components (60.3% of variance) | 50 | 40 MB | 0.885 | 86.2% |

Training took about 2.1 seconds on all 500 features and 0.04 to 0.07 seconds on 10; exact times vary by machine.

- Plain top-10 selection chose the repayment rate and nine snapshots of it, so the model saw one behaviour ten times and lost accuracy.
- Removing near-duplicates kept the real drivers and matched the full model at 2% of the memory.
- PCA keeps the directions of greatest variance, which are not the ones that predict default: 10 components lose accuracy, 50 almost recover it, and 90% of the variance needs 332 components.

Outputs are written to `outputs/`: `reduction_comparison.csv`, `top10_features.csv` and `top10_distinct_features.csv`.
