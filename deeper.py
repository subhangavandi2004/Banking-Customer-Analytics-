"""Deeper checks: SQL examples, unit economics, model evaluation, test power."""
import sqlite3
import numpy as np, pandas as pd
from scipy.stats import norm
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import train_test_split
import bank

CAC, RETENTION_COST = 500, 200  # assumed, rupees per customer

QUERIES = {
"cohort_retention": """
WITH m AS (SELECT DISTINCT customer_id, MIN(day/30,5) AS month FROM transactions),
f AS (SELECT customer_id, MIN(month) AS cohort FROM m GROUP BY 1),
x AS (SELECT f.cohort, m.month - f.cohort AS age, COUNT(*) AS active
      FROM m JOIN f USING (customer_id) GROUP BY 1,2)
SELECT cohort+1 AS cohort_month, age, active,
       ROUND(1.0*active/FIRST_VALUE(active) OVER (PARTITION BY cohort ORDER BY age),3) AS retention
FROM x ORDER BY 1,2""",
"rolling_average": """
WITH m AS (SELECT customer_id, MIN(day/30,5)+1 AS month, SUM(amount) AS value
           FROM transactions GROUP BY 1,2)
SELECT *, AVG(value) OVER (PARTITION BY customer_id ORDER BY month
       RANGE BETWEEN 2 PRECEDING AND CURRENT ROW) AS avg_active_months_in_last_3
FROM m LIMIT 10""",
"profit_rank": """
SELECT s.segment, c.customer_id, s.annual_profit, c.products,
       RANK() OVER (PARTITION BY s.segment ORDER BY s.annual_profit DESC) AS rank_in_segment
FROM customers c JOIN scores s USING (customer_id)
ORDER BY rank_in_segment, s.segment LIMIT 12""",
"possible_duplicates": """
SELECT customer_id, day, amount, COUNT(*) AS copies
FROM transactions GROUP BY 1,2,3 HAVING COUNT(*) > 1""",
"join_validation": """
SELECT (SELECT COUNT(*) FROM transactions) AS raw_rows,
       COUNT(*) AS joined_rows
FROM transactions t JOIN customers c USING (customer_id) JOIN scores s USING (customer_id)""",
}

def power(p1, p2, n):
    se0 = np.sqrt(2 * (p1 + p2) / 2 * (1 - (p1 + p2) / 2) / n)
    se1 = np.sqrt((p1 * (1 - p1) + p2 * (1 - p2)) / n)
    return norm.cdf((abs(p1 - p2) - 1.96 * se0) / se1)

def main():
    df, _, t = bank.load()
    df["segment"] = bank.segment(df)
    model, _ = bank.churn_model(df)
    df["churn_prob"] = model.predict_proba(df[bank.FEATURES])[:, 1]
    df["annual_profit"], df["clv"] = bank.profit(df)

    df["revenue"] = 0.02 * df.spend + 0.02 * df.balance
    df["clv_after_cac"] = df.clv - CAC
    g = df.groupby("segment")
    seg = g[["txns", "products", "revenue", "annual_profit", "clv", "clv_after_cac"]].mean()
    seg.insert(0, "customers", g.size())
    seg["avg_txn_value"] = g.spend.sum() / g.txns.sum()
    seg["retained"] = 1 - g.churned.mean()
    print(seg.round(2).T.to_string())

    db = sqlite3.connect(":memory:")
    c, _ = bank.simulate()
    c.to_sql("customers", db, index=False); t.to_sql("transactions", db, index=False)
    df[["customer_id", "segment", "annual_profit"]].to_sql("scores", db, index=False)
    for name, q in QUERIES.items():
        r = pd.read_sql(q, db)
        print(f"\n{name}: {len(r)} rows\n{r.head(8).to_string(index=False)}")

    # threshold is chosen on training data only, then applied once to the holdout
    tr, te = train_test_split(df, test_size=0.25, stratify=df.churned, random_state=bank.SEED)
    grid = np.arange(0.05, 0.6, 0.01)
    f1 = [precision_recall_fscore_support(tr.churned, tr.churn_prob >= k, average="binary",
          zero_division=0)[2] for k in grid]
    k = grid[int(np.argmax(f1))]
    pred = te.churn_prob >= k
    print("\nthreshold", round(float(k), 2), "precision/recall/F1",
          np.round(precision_recall_fscore_support(te.churned, pred, average="binary")[:3], 3),
          "AUC", round(roc_auc_score(te.churned, te.churn_prob), 3))
    print("confusion [[TN FP],[FN TP]]", confusion_matrix(te.churned, pred).tolist())
    q = pd.qcut(te.churn_prob, 5, labels=False)
    print(te.groupby(q)[["churn_prob", "churned"]].mean().round(3).to_string())

    ab = bank.ab_test(df)
    base = df.churn_prob.nlargest(int(len(df) * 0.6)).mean()
    n = min(ab["n_control"], ab["n_treat"])
    print("base", round(float(base), 3), "planned diff", round(float(-0.2 * base), 4),
          "power at n", round(float(power(base, 0.8 * base, n)), 3))

if __name__ == "__main__":
    main()
