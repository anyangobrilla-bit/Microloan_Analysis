# ============================================================
# MICROLOAN TRANSACTION DATA ANALYSIS
# Feature selection and PCA on 500 features, with size, speed and
# accuracy measured before and after each step.
# ============================================================
import os
import time

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, r_regression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(42)
N_ROWS = int(os.environ.get("N_ROWS", 200_000))   # one month of borrowers
os.makedirs("outputs", exist_ok=True)

# ------------------------------------------------------------
# 1. Simulate one month of borrower-level transaction features
# ------------------------------------------------------------
print(f"1. Simulating {N_ROWS:,} borrowers x 500 features...")

# 20 behaviour drivers a lender would recognise
drivers = {
    "repayment_rate_6m": rng.beta(8, 2, N_ROWS),
    "days_late_last_loan": rng.poisson(3, N_ROWS).astype(float),
    "loans_taken_12m": rng.poisson(4, N_ROWS).astype(float),
    "loan_amount_ksh": rng.lognormal(8.5, 0.7, N_ROWS),
    "mpesa_inflow_avg_ksh": rng.lognormal(9.5, 0.8, N_ROWS),
    "mpesa_outflow_avg_ksh": rng.lognormal(9.4, 0.8, N_ROWS),
    "betting_paybill_share": rng.beta(1, 12, N_ROWS),
    "airtime_topups_month": rng.poisson(10, N_ROWS).astype(float),
    "fuliza_overdraft_days": rng.poisson(2, N_ROWS).astype(float),
    "account_age_months": rng.integers(1, 120, N_ROWS).astype(float),
    "balance_min_ksh": rng.lognormal(6.0, 1.2, N_ROWS),
    "balance_avg_ksh": rng.lognormal(7.5, 1.0, N_ROWS),
    "salary_credits_month": rng.poisson(1, N_ROWS).astype(float),
    "agent_withdrawals_month": rng.poisson(6, N_ROWS).astype(float),
    "night_transactions_share": rng.beta(2, 15, N_ROWS),
    "unique_recipients_month": rng.poisson(12, N_ROWS).astype(float),
    "school_fee_payments": rng.poisson(0.3, N_ROWS).astype(float),
    "utility_payments_month": rng.poisson(2, N_ROWS).astype(float),
    "loan_to_inflow_ratio": None,          # derived below
    "sim_age_months": rng.integers(1, 180, N_ROWS).astype(float),
}
drivers["loan_to_inflow_ratio"] = drivers["loan_amount_ksh"] / drivers["mpesa_inflow_avg_ksh"]
base = pd.DataFrame(drivers).astype("float32")

# 480 further columns, as real logs have: daily and weekly snapshots of
# the same behaviours (correlated with a driver plus noise) and pure noise
cols = {}
names = list(base.columns)
for i in range(400):
    src = names[i % 20]
    z = (base[src] - base[src].mean()) / base[src].std()
    cols[f"{src}_snap{i // 20 + 1}"] = (z + rng.normal(0, 0.8, N_ROWS)).astype("float32")
for i in range(80):
    cols[f"misc_field_{i + 1}"] = rng.normal(0, 1, N_ROWS).astype("float32")
X = pd.concat([base, pd.DataFrame(cols)], axis=1)

# Default depends on a handful of drivers
z = lambda c: (base[c] - base[c].mean()) / base[c].std()
logit = (-2.2 - 1.4 * z("repayment_rate_6m") + 1.0 * z("days_late_last_loan")
         + 0.8 * z("betting_paybill_share") + 0.7 * z("fuliza_overdraft_days")
         + 0.6 * z("loan_to_inflow_ratio") - 0.4 * z("account_age_months")
         - 0.3 * z("salary_credits_month"))
y = (rng.random(N_ROWS) < 1 / (1 + np.exp(-logit))).astype(int)
print(f"   Shape: {X.shape}, default rate: {y.mean() * 100:.1f}%")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y)


def evaluate(label, Xtr, Xte):
    """Fit a logistic regression and record size, speed and accuracy."""
    scaler = StandardScaler()
    Xtr_s, Xte_s = scaler.fit_transform(Xtr), scaler.transform(Xte)
    t0 = time.perf_counter()
    model = LogisticRegression(max_iter=1000).fit(Xtr_s, y_train)
    fit_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    prob = model.predict_proba(Xte_s)[:, 1]
    score_s = time.perf_counter() - t0
    n_cols = Xtr.shape[1]
    return {
        "dataset": label,
        "columns": n_cols,
        "memory_mb": round((len(Xtr) + len(Xte)) * n_cols * 4 / 1e6, 1),
        "train_seconds": round(fit_s, 2),
        "score_seconds": round(score_s, 3),
        "accuracy": round(accuracy_score(y_test, prob > 0.5), 4),
        "auc": round(roc_auc_score(y_test, prob), 4),
    }


results = []

# ------------------------------------------------------------
# 2. Baseline: all 500 features
# ------------------------------------------------------------
print("\n2. Baseline model on all 500 features...")
results.append(evaluate("All 500 features", X_train, X_test))

# ------------------------------------------------------------
# 3. Feature selection: the 10 features that correlate most strongly
#    with default (absolute Pearson correlation)
# ------------------------------------------------------------
def abs_correlation(X_part, y_part):
    return np.abs(r_regression(X_part, y_part))


print("\n3. Selecting the 10 features that correlate most strongly with default...")
t0 = time.perf_counter()
selector = SelectKBest(abs_correlation, k=10).fit(X_train, y_train)
select_s = time.perf_counter() - t0
top10 = X.columns[selector.get_support()]
corr = X_train[top10].corrwith(pd.Series(y_train, index=X_train.index))
top_table = (pd.DataFrame({"correlation_with_default": corr.round(3)})
             .reindex(corr.abs().sort_values(ascending=False).index))
print(top_table.to_string())
top_table.to_csv("outputs/top10_features.csv")
results.append(evaluate("Top 10 features", X_train[top10], X_test[top10]))

# The top 10 are near-copies of one behaviour (repayment rate snapshots).
# Rank all features by correlation, but skip any feature correlated above 0.7
# with one already chosen, so the 10 cover different behaviours.
ranked = pd.Series(abs_correlation(X_train, y_train), index=X.columns).sort_values(ascending=False)
sample = X_train.sample(min(20_000, len(X_train)), random_state=2)
distinct = []
for feat in ranked.index:
    if all(abs(np.corrcoef(sample[feat], sample[c])[0, 1]) < 0.7 for c in distinct):
        distinct.append(feat)
    if len(distinct) == 10:
        break
print("\nTop 10 after removing near-duplicates (|r| >= 0.7):")
for i, f in enumerate(distinct, 1):
    print(f"   {i:2d}. {f}  (|r| = {ranked[f]:.3f})")
pd.Series(distinct, name="feature").to_csv("outputs/top10_distinct_features.csv", index=False)
results.append(evaluate("Top 10, near-duplicates removed", X_train[distinct], X_test[distinct]))

# ------------------------------------------------------------
# 4. PCA: compress all 500 features into a few components
# ------------------------------------------------------------
print("\n4. Compressing 500 features with PCA...")
scaler = StandardScaler().fit(X_train)
for k in (10, 50):
    t0 = time.perf_counter()
    pca = PCA(n_components=k, svd_solver="randomized", random_state=42)
    Ptr = pca.fit_transform(scaler.transform(X_train))
    Pte = pca.transform(scaler.transform(X_test))
    pca_s = time.perf_counter() - t0
    var = pca.explained_variance_ratio_.sum()
    print(f"   {k} components keep {var * 100:.1f}% of the variance (PCA took {pca_s:.1f}s)")
    r = evaluate(f"PCA, {k} components", Ptr, Pte)
    r["variance_kept_pct"] = round(float(var) * 100, 1)
    results.append(r)

# Components needed for 90% of the variance
pca_full = PCA(n_components=0.90, svd_solver="full").fit(
    scaler.transform(X_train.sample(min(20_000, len(X_train)), random_state=1)))
print(f"   Components needed for 90% of the variance: {pca_full.n_components_}")

# ------------------------------------------------------------
# 5. Compare
# ------------------------------------------------------------
summary = pd.DataFrame(results)
print("\n5. Size, speed and accuracy")
print(summary.to_string(index=False))
summary.to_csv("outputs/reduction_comparison.csv", index=False)
print(f"\nFeature selection itself took {select_s:.1f}s.")
