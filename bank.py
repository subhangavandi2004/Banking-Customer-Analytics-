"""Banking customer analytics and A/B test on SIMULATED data. Run: python bank.py"""
import sqlite3
import numpy as np, pandas as pd
from scipy.stats import norm
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED, N = 42, 10_000
FEATURES = ["tenure", "txns", "spend", "recency", "products", "complaints"]

def simulate():
    """Features cover Jan-Jun; churn is observed afterwards, so there is no leakage."""
    rng = np.random.default_rng(SEED)
    c = pd.DataFrame({"customer_id": np.arange(N), "tenure": rng.integers(1, 121, N),
        "products": rng.integers(1, 5, N), "complaints": rng.poisson(0.2, N),
        "balance": rng.lognormal(10, 1, N).round(2)})
    activity = rng.gamma(2, 1, N)
    counts = rng.poisson(activity * 12)
    ids = np.repeat(c.customer_id.values, counts)
    t = pd.DataFrame({"customer_id": ids, "day": rng.integers(0, 181, len(ids)),
                      "amount": rng.lognormal(6.5, 0.9, len(ids)).round(2)})
    last = t.groupby("customer_id").day.max().reindex(c.customer_id).fillna(0)
    z = (-1.2 - 0.6 * activity - 0.35 * c.products + 0.8 * c.complaints
         - 0.008 * c.tenure + 0.012 * (180 - last.values) + 1.0)
    c["churned"] = rng.binomial(1, 1 / (1 + np.exp(-z)))
    return c, t

SQL = """
SELECT c.*, COUNT(t.amount) AS txns, COALESCE(SUM(t.amount),0) AS spend,
       180 - COALESCE(MAX(t.day),0) AS recency
FROM customers c LEFT JOIN transactions t USING (customer_id)
GROUP BY c.customer_id ORDER BY c.customer_id"""

MONTHLY = """
WITH m AS (SELECT MIN(day/30, 5) + 1 AS month, COUNT(*) AS txns,
                  COUNT(DISTINCT customer_id) AS active, SUM(amount) AS value
           FROM transactions GROUP BY 1)
SELECT *, value - LAG(value) OVER (ORDER BY month) AS value_change FROM m"""

def load():
    c, t = simulate()
    db = sqlite3.connect(":memory:")
    c.to_sql("customers", db, index=False); t.to_sql("transactions", db, index=False)
    return pd.read_sql(SQL, db), pd.read_sql(MONTHLY, db), t

def segment(df):
    X = df[["txns", "spend", "recency", "products", "balance"]].copy()
    X[["spend", "balance"]] = np.log1p(X[["spend", "balance"]])
    return KMeans(4, n_init=10, random_state=SEED).fit_predict(StandardScaler().fit_transform(X))

def churn_model(df):
    tr, te = train_test_split(df, test_size=0.25, stratify=df.churned, random_state=SEED)
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(tr[FEATURES], tr.churned)
    p = m.predict_proba(te[FEATURES])[:, 1]
    top = te.churned.values[np.argsort(-p)][: len(te) // 10]
    metrics = {"auc": roc_auc_score(te.churned, p), "brier": brier_score_loss(te.churned, p),
               "base_rate": te.churned.mean(), "top_decile_rate": top.mean()}
    return m, metrics

def profit(df):
    """Illustrative assumptions (rupees, 6 months): 1% fee on spend, 2% annual margin
    on balance, Rs 150 per product to serve. Lifetime value: 5 years, 10% discount rate."""
    annual = 2 * (0.01 * df.spend - 150 * df.products) + 0.02 * df.balance
    keep = 1 - np.clip(2 * df.churn_prob, 0, 0.95)   # 6-month risk roughly annualised
    clv = sum(annual * keep ** y / 1.10 ** y for y in range(1, 6))
    return annual, clv

def sample_size(p1, p2, alpha=0.05, power=0.8):
    """Per-group size for a two-sided two-proportion z-test."""
    pbar = (p1 + p2) / 2
    a = norm.ppf(1 - alpha / 2) * np.sqrt(2 * pbar * (1 - pbar))
    b = norm.ppf(power) * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))
    return int(np.ceil((a + b) ** 2 / (p1 - p2) ** 2))

def two_prop_test(x1, n1, x2, n2):
    """Difference (group 2 minus group 1), two-sided p-value and 95% CI."""
    p1, p2 = x1 / n1, x2 / n2
    pool = (x1 + x2) / (n1 + n2)
    z = (p2 - p1) / np.sqrt(pool * (1 - pool) * (1 / n1 + 1 / n2))
    se = np.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    d = p2 - p1
    return d, 2 * norm.sf(abs(z)), (d - 1.96 * se, d + 1.96 * se)

def ab_test(df):
    """Hypothetical campaign. The 20% relative churn reduction is ASSUMED in the simulation."""
    rng = np.random.default_rng(SEED + 1)
    e = df.nlargest(int(len(df) * 0.6), "churn_prob").copy()
    e["group"] = rng.permutation(np.arange(len(e)) % 2)
    outcome = rng.binomial(1, e.churn_prob * np.where(e.group == 1, 0.8, 1.0))
    g = [outcome[e.group.values == k] for k in (0, 1)]
    d, p, ci = two_prop_test(g[0].sum(), len(g[0]), g[1].sum(), len(g[1]))
    base = e.churn_prob.mean()
    return {"n_control": len(g[0]), "n_treat": len(g[1]), "control": g[0].mean(), "treat": g[1].mean(),
            "diff": d, "p": p, "ci": ci, "needed": sample_size(base, base * 0.8),
            "value_saved": e.annual_profit.mean()}

def main():
    df, monthly, t = load()
    df["segment"] = segment(df)
    model, m = churn_model(df)
    df["churn_prob"] = model.predict_proba(df[FEATURES])[:, 1]
    df["annual_profit"], df["clv"] = profit(df)
    seg = df.groupby("segment").agg(customers=("churned", "size"), churn=("churned", "mean"),
          txns=("txns", "mean"), profit=("annual_profit", "mean"), clv=("clv", "mean"))
    top20 = df.clv.nlargest(len(df) // 5).sum() / df.clv.sum()
    print(f"Customers {len(df)}, transactions {len(t)}\n", monthly.to_string(index=False))
    print(seg.round(3).to_string()); print({k: round(float(v), 3) for k, v in m.items()})
    print(f"Top 20% share of CLV {top20:.1%}; loss-making {(df.annual_profit < 0).mean():.1%}")
    ab = ab_test(df); print(ab)
    # campaign economics: assumed Rs 200 per treated customer, one year of profit saved
    for bound in (-ab["diff"], -ab["ci"][1], -ab["ci"][0]):
        print("net per treated customer", round(float(bound * ab["value_saved"] - 200), 1))
    seg.to_csv("segments.csv")

if __name__ == "__main__":
    main()
