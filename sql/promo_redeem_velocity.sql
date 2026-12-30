-- Rule: promo_redeem_velocity (DuckDB, window function).
-- Promo-coded transactions in the trailing 7 days, per account (RANGE frame, inclusive).
-- Score = peak count. Mirrors rules.pandas_rules.promo_redeem_velocity.
WITH promo AS (
    SELECT user_id, ts
    FROM transactions
    WHERE promo_code IS NOT NULL
),
windowed AS (
    SELECT user_id,
           COUNT(*) OVER (
               PARTITION BY user_id
               ORDER BY ts
               RANGE BETWEEN INTERVAL 7 DAY PRECEDING AND CURRENT ROW
           ) AS n_7d
    FROM promo
)
SELECT user_id, MAX(n_7d)::DOUBLE AS score
FROM windowed
GROUP BY user_id;
