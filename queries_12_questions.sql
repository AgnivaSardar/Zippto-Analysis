-- Zippto Night Owl: DuckDB SQL Queries for the 12 Business Questions (M3)
-- Assumptions:
--   * 'orders' = cleaned delivered orders (IST timestamps, duplicates & test orders removed)
--   * 'store_nights' = complete cross-join of 16 night_enabled stores x 56 post-launch dates (incl. 0-order nights)
--   * 'exp' = experiment_assignment.csv (42,000 assigned users)
--   * Night = 00:00 to 04:00 IST (is_night = TRUE) | Since launch = >= 2026-09-28 00:00 IST (since_launch = TRUE)

-- Q1: How many delivered orders are there after cleaning (all 16 weeks)?
SELECT COUNT(*) AS delivered_orders
FROM orders;

-- Q2: What is the net GMV (GMV minus refunds) by city since launch? Rank the cities.
SELECT
    city,
    ROUND(SUM(net_gmv), 2) AS net_gmv_inr
FROM orders
WHERE since_launch
GROUP BY city
ORDER BY net_gmv_inr DESC;

-- Q3: What share of orders since launch are night orders (%)?
SELECT
    ROUND(100.0 * AVG(CASE WHEN is_night THEN 1 ELSE 0 END), 2) AS night_order_share_pct
FROM orders
WHERE since_launch;

-- Q4: What is the average order value (GMV) of night orders and of day orders since launch?
SELECT
    CASE WHEN is_night THEN 'Night (00:00-04:00)' ELSE 'Day (04:00-24:00)' END AS window_name,
    ROUND(AVG(gmv), 2) AS aov_inr
FROM orders
WHERE since_launch
GROUP BY is_night
ORDER BY is_night DESC;

-- Q5: What is the on-time % (delivered within the promised minutes) for night and for day orders since launch?
SELECT
    CASE WHEN is_night THEN 'Night (00:00-04:00)' ELSE 'Day (04:00-24:00)' END AS window_name,
    ROUND(100.0 * AVG(CASE WHEN on_time THEN 1 ELSE 0 END), 2) AS on_time_pct
FROM orders
WHERE since_launch
GROUP BY is_night
ORDER BY is_night DESC;

-- Q6: Contribution margin per order for night and day orders since launch
-- (Net revenue after discounts minus rider, packaging, and night store cost incl. 0-order store-nights)
WITH sc AS (
    SELECT SUM(night_store_cost) AS total_night_store_cost
    FROM store_nights
)
SELECT
    CASE WHEN o.is_night THEN 'Night (00:00-04:00)' ELSE 'Day (04:00-24:00)' END AS window_name,
    COUNT(*) AS orders,
    ROUND(SUM(o.var_margin), 2) AS total_var_margin_inr,
    ROUND(CASE WHEN o.is_night THEN MAX(sc.total_night_store_cost) ELSE 0.0 END, 2) AS store_cost_inr,
    ROUND((SUM(o.var_margin) - CASE WHEN o.is_night THEN MAX(sc.total_night_store_cost) ELSE 0.0 END) / COUNT(*), 2) AS cm_per_order_inr
FROM orders o
CROSS JOIN sc
WHERE o.since_launch
GROUP BY o.is_night
ORDER BY o.is_night DESC;

-- Q7: Which city has the most negative contribution margin per night order?
WITH city_sc AS (
    SELECT city, SUM(night_store_cost) AS city_store_cost
    FROM store_nights
    GROUP BY city
)
SELECT
    o.city,
    COUNT(*) AS night_orders,
    ROUND((SUM(o.var_margin) - MAX(c.city_store_cost)) / COUNT(*), 2) AS night_cm_per_order_inr
FROM orders o
JOIN city_sc c ON o.city = c.city
WHERE o.since_launch AND o.is_night
GROUP BY o.city
ORDER BY night_cm_per_order_inr ASC
LIMIT 1;

-- Q8: Night repeat rate: of customers with >= 1 night order since launch, what % placed 2 or more?
SELECT
    ROUND(100.0 * AVG(CASE WHEN night_order_cnt >= 2 THEN 1 ELSE 0 END), 2) AS night_repeat_rate_pct
FROM (
    SELECT customer_id, COUNT(*) AS night_order_cnt
    FROM orders
    WHERE since_launch AND is_night
    GROUP BY customer_id
);

-- Q9: Refund rate (refunded GMV as % of GMV) for night and day orders since launch
SELECT
    CASE WHEN is_night THEN 'Night (00:00-04:00)' ELSE 'Day (04:00-24:00)' END AS window_name,
    ROUND(100.0 * SUM(refund_amt) / SUM(gmv), 2) AS refund_rate_pct
FROM orders
WHERE since_launch
GROUP BY is_night
ORDER BY is_night DESC;

-- Q10: How many duplicate order rows did you remove? (Audited during raw ingestion)
-- Answer: 3,702 rows removed (deduplicating on order_id, preferring 'app' over 'legacy_pos')
SELECT
    COUNT(*) - COUNT(DISTINCT order_id) AS duplicate_rows_removed
FROM raw_orders;

-- Q11: How many raw rows have timestamps stamped in UTC?
SELECT
    COUNT(*) AS raw_utc_rows
FROM raw_orders
WHERE CAST(created_at AS VARCHAR) LIKE '%Z';

-- Q12: Experiment: night orders per assigned user in free_delivery vs control since launch, and % lift
WITH user_night AS (
    SELECT customer_id, COUNT(*) AS n_orders
    FROM orders
    WHERE since_launch AND is_night
    GROUP BY customer_id
),
grp AS (
    SELECT
        e.experiment_group,
        COUNT(*) AS assigned_users,
        SUM(COALESCE(u.n_orders, 0)) AS total_night_orders,
        ROUND(AVG(COALESCE(u.n_orders, 0)), 4) AS night_orders_per_user
    FROM exp e
    LEFT JOIN user_night u ON e.customer_id = u.customer_id
    GROUP BY e.experiment_group
)
SELECT
    MAX(CASE WHEN experiment_group = 'free_delivery' THEN night_orders_per_user END) AS free_delivery_orders_per_user,
    MAX(CASE WHEN experiment_group = 'control' THEN night_orders_per_user END) AS control_orders_per_user,
    ROUND(
        100.0 * (
            MAX(CASE WHEN experiment_group = 'free_delivery' THEN night_orders_per_user END)
            - MAX(CASE WHEN experiment_group = 'control' THEN night_orders_per_user END)
        ) / MAX(CASE WHEN experiment_group = 'control' THEN night_orders_per_user END),
        2
    ) AS lift_pct
FROM grp;
