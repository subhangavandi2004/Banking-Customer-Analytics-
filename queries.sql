-- cohort_retention
WITH m AS (SELECT DISTINCT customer_id, MIN(day/30,5) AS month FROM transactions),
f AS (SELECT customer_id, MIN(month) AS cohort FROM m GROUP BY 1),
x AS (SELECT f.cohort, m.month - f.cohort AS age, COUNT(*) AS active
      FROM m JOIN f USING (customer_id) GROUP BY 1,2)
SELECT cohort+1 AS cohort_month, age, active,
       ROUND(1.0*active/FIRST_VALUE(active) OVER (PARTITION BY cohort ORDER BY age),3) AS retention
FROM x ORDER BY 1,2;

-- rolling_average
WITH m AS (SELECT customer_id, MIN(day/30,5)+1 AS month, SUM(amount) AS value
           FROM transactions GROUP BY 1,2)
SELECT *, AVG(value) OVER (PARTITION BY customer_id ORDER BY month
       RANGE BETWEEN 2 PRECEDING AND CURRENT ROW) AS avg_active_months_in_last_3
FROM m LIMIT 10;

-- profit_rank
SELECT s.segment, c.customer_id, s.annual_profit, c.products,
       RANK() OVER (PARTITION BY s.segment ORDER BY s.annual_profit DESC) AS rank_in_segment
FROM customers c JOIN scores s USING (customer_id)
ORDER BY rank_in_segment, s.segment LIMIT 12;

-- possible_duplicates
SELECT customer_id, day, amount, COUNT(*) AS copies
FROM transactions GROUP BY 1,2,3 HAVING COUNT(*) > 1;

-- join_validation
SELECT (SELECT COUNT(*) FROM transactions) AS raw_rows,
       COUNT(*) AS joined_rows
FROM transactions t JOIN customers c USING (customer_id) JOIN scores s USING (customer_id);

-- customer_profitability
WITH t AS (SELECT customer_id, COUNT(*) AS txns, SUM(amount) AS spend, AVG(amount) AS avg_value
           FROM transactions GROUP BY 1)
SELECT c.customer_id, s.segment, COALESCE(t.txns,0) AS txns, t.avg_value,
       0.02*COALESCE(t.spend,0) + 0.02*c.balance AS yearly_revenue,
       0.02*COALESCE(t.spend,0) + 0.02*c.balance - 300*c.products AS yearly_profit
FROM customers c
JOIN scores s USING (customer_id)
LEFT JOIN t USING (customer_id)
ORDER BY yearly_profit DESC;

