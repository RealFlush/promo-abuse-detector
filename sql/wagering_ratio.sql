-- Rule: wagering_ratio (DuckDB).
-- Bonus cashed out (a withdrawal after the grant) while completed_ratio is below 5%.
-- Score = 1 / max(completed_ratio, 0.001), keeping the largest per account.
-- Mirrors rules.pandas_rules.wagering_ratio.
SELECT b.user_id,
       MAX(1.0 / GREATEST(b.completed_ratio, 0.001)) AS score
FROM bonuses AS b
JOIN transactions AS w
  ON w.user_id = b.user_id
 AND w.type = 'withdraw'
 AND w.ts > b.grant_ts
GROUP BY b.user_id;
