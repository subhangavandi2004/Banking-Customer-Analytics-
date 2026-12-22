# Banking Customer Analytics and A/B Testing (simulated data)

Self-directed project. No real bank or customer data, and no real campaign.

Run: `pip install -r requirements.txt`, then `python bank.py` and `pytest`.

## Steps
1. SQL (SQLite): per-customer transaction summary and monthly trend.
2. K-means: four customer segments.
3. Logistic regression: churn after a 6-month window, tested on a 25% holdout.
4. Profitability and 5-year lifetime value (assumptions are in `profit()`).
5. Hypothetical retention A/B test on the 60% of customers with the highest risk.

## Results
- 10,000 customers, 239,626 transactions.
- Churn model: ROC-AUC 0.77, Brier 0.089. Top 10% by risk churned at 38% against 11% overall.
- Top 20% of customers hold 88% of total lifetime value; 34% are loss-making.
- A/B test: churn 15.6% control, 14.5% treatment. Difference -1.1 points,
  95% CI -2.9 to +0.7, p = 0.22. **Not statistically significant.**
- Planned sample size: 1,776 per group (80% power, 5% significance, 20% relative reduction).
- At an assumed Rs 200 per customer, the campaign loses money across the whole interval.

## Limits
- Data and the 20% campaign effect are simulated assumptions.
- Segmentation and value scores include all customers; only the churn metrics use a holdout.
- Lifetime value is a simple estimate that projects risk and profit forward unchanged.

## Deeper analysis (`python deeper.py`)

### Data
The 10,000 customers were not sampled from a bank. They are generated in `simulate()` with a fixed seed.

### A/B test design
- Eligible: the 60% of customers with the highest predicted churn risk (6,000).
- Assignment: random, half each (3,000 control, 3,000 treatment).
- Primary metric: churn rate.
- Suggested guardrails (not simulated or measured): complaints, opt-outs, margin per customer.
- Power: about 95% to detect the planned 3.4 point reduction.
- Why not significant: the observed reduction (1.1 points) was much smaller than planned.
  The 20% effect was built into the simulation, so this draw missed it by chance.
  With real data we would not know that; the interval suggests an effect under 2.9 points.
- Cost: Rs 200 per treated customer (assumed).

### Unit economics (assumptions)
- Revenue per year: 2% of six-month spend (1% fee, doubled) plus 2% margin on balance.
- Cost to serve: Rs 300 per product per year. Acquisition: Rs 500 once. Retention offer: Rs 200.
- Lifetime value: 5 years, 10% discount rate, constant profit and churn risk
  (six-month risk doubled, capped at 95%). Acquisition cost is subtracted separately.

| Segment | Customers | Retained | Yearly profit (Rs) | Lifetime value after acquisition (Rs) | Suggested action |
|---|---|---|---|---|---|
| Many products, low profit | 3,709 | 91% | 49 | -348 | Lower cost to serve; no more cross-sell |
| Fewer products, profitable | 3,639 | 84% | 612 | 583 | Test cross-sell and retention |
| Inactive | 335 | 53% | -52 | -554 | No paid offer without a cheaper channel |
| Frequent, high value | 2,317 | 97% | 1,005 | 2,781 | Protect service quality |

The actions are hypotheses to test, not proven effects.

### SQL (`QUERIES` in `deeper.py`)
CTEs, joins, window functions, cohort retention (cohort = first transaction month), rolling
averages over active months, profit ranking, duplicate check (none found) and join row-count check.

### Churn model evaluation (25% holdout)
- ROC-AUC 0.77. At threshold 0.17 (chosen on training data): precision 0.30, recall 0.51, F1 0.38.
- Confusion matrix: TN 1,866, FP 348, FN 139, TP 147.
- Calibration by risk fifth, predicted vs actual: 2/1%, 5/6%, 8/7%, 13/14%, 30/30%.
- Leakage: features come from the six months before the churn outcome.
- Not done: out-of-time validation and PSI, because there is only one time window.

## Hypotheses and break-even
- H0: churn is the same in control and treatment. H1: it differs (two-sided, 5% level).
- p = 0.22 is above 0.05, so H0 is not rejected. This does not show the effect is zero.
- Sample size uses the two-proportion z-test formula in `sample_size()`.
- Average yearly profit of an eligible customer is about Rs 367 and the offer costs Rs 200.
  Break-even needs a churn reduction of 200 / 367 = about 54 points, but control churn is only 15.6%.
  This counts one year of profit; a longer horizon would lower the break-even point.

## Drift (not measured here)
PSI compares the spread of a score or feature between two periods:
sum of (new% - old%) x ln(new% / old%) over bins. A common rule of thumb:
below 0.1 stable, 0.1 to 0.25 watch, above 0.25 investigate.

## Data dictionary
| Column | Meaning |
|---|---|
| customer_id | Simulated customer identifier |
| tenure | Months with the bank |
| products | Number of products held (1 to 4) |
| complaints | Complaint count |
| balance | Account balance (Rs) |
| churned | 1 if the customer left after the six-month window |
| day | Transaction day, 0 to 180 |
| amount | Transaction amount (Rs) |
| txns, spend | Six-month transaction count and total |
| recency | Days since last transaction (180 if none) |

## SQL
See `queries.sql`. It expects the tables `customers`, `transactions` and `scores`.
