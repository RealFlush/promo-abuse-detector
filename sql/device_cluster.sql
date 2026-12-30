-- Rule: device_cluster (DuckDB).
-- For every bonus grant: distinct accounts on the same device with a grant within +/- 7 days.
-- Score per account = largest cluster it sits in. Mirrors rules.pandas_rules.device_cluster.
WITH grants AS (
    SELECT b.user_id, b.grant_ts, u.device_id
    FROM bonuses AS b
    JOIN users AS u USING (user_id)
),
clusters AS (
    SELECT a.user_id,
           COUNT(DISTINCT o.user_id) AS cluster_size
    FROM grants AS a
    JOIN grants AS o
      ON o.device_id = a.device_id
     AND o.grant_ts BETWEEN a.grant_ts - INTERVAL 7 DAY AND a.grant_ts + INTERVAL 7 DAY
    GROUP BY a.user_id, a.grant_ts
)
SELECT user_id, MAX(cluster_size)::DOUBLE AS score
FROM clusters
GROUP BY user_id;
