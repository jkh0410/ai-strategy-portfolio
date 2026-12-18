-- B Day Fun Thing Read-Only Database Audit Queries
-- Verified against Supabase PostgreSQL (2026-12-10 KST)
-- Note: Outputs only aggregate totals; no personal records or credentials included.

-- Query 1: Overall wishlist display vs. donations record totals
WITH w AS (
  SELECT
    count(*) AS items,
    count(*) FILTER (WHERE price > 0 AND funded >= price) AS reached,
    sum(price) AS goal_krw,
    sum(funded) AS display_krw,
    count(*) FILTER (WHERE funded IS NULL OR price <= 0) AS anomalous
  FROM public.wishlist
),
d AS (
  SELECT
    count(*) AS records,
    sum(amount) AS records_krw,
    count(DISTINCT NULLIF(lower(trim(name)), '')) AS distinct_display_names,
    count(*) FILTER (WHERE NULLIF(trim(name), '') IS NULL) AS no_name,
    count(*) FILTER (WHERE amount <= 0 OR amount IS NULL) AS invalid_amounts,
    min(created_at AT TIME ZONE 'Asia/Seoul')::date AS first_day,
    max(created_at AT TIME ZONE 'Asia/Seoul')::date AS last_day
  FROM public.donations
)
SELECT
  (CURRENT_TIMESTAMP AT TIME ZONE 'Asia/Seoul')::text AS checked_kst,
  w.*,
  d.*
FROM w CROSS JOIN d;

-- Query 2: Item-level reconciliation (detects 21,230 KRW difference across 5 items)
WITH w AS (
  SELECT trim(name) AS gift_key, count(*) AS n, sum(funded) AS displayed
  FROM public.wishlist
  GROUP BY trim(name)
),
d AS (
  SELECT trim(gift) AS gift_key, count(*) AS n, sum(amount) AS donated
  FROM public.donations
  GROUP BY trim(gift)
),
j AS (
  SELECT
    w.n AS items,
    d.n AS records,
    coalesce(displayed, 0) - coalesce(donated, 0) AS diff
  FROM w FULL JOIN d USING (gift_key)
)
SELECT
  count(*) FILTER (WHERE items > 1) AS duplicate_item_names,
  coalesce(sum(records) FILTER (WHERE items IS NULL), 0) AS unmatched_donation_rows,
  count(*) FILTER (WHERE diff <> 0) AS different_keys,
  sum(diff) AS difference_krw
FROM j;

-- Query 3: Distinct display name & missing date check
SELECT
  COUNT(DISTINCT name) AS raw_distinct_names,
  COUNT(*) AS records,
  COUNT(DISTINCT id) AS distinct_record_ids,
  COUNT(*) FILTER (WHERE created_at IS NULL) AS missing_dates
FROM public.donations;
