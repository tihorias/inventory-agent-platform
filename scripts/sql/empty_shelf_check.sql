-- Empty-shelf check: are items sitting at 0 on hand while stock is on order,
-- and which rule decided to order nothing?
--   make empty-shelf-check            (uses dev_gold)
-- Expected dates only, like the agent sees them.

WITH next_arrival AS (
  SELECT as_of_date, store_id, item_id,
         MIN(IF(expected_arrival_date > as_of_date, expected_arrival_date, NULL)) AS next_expected_arrival,
         SUM(quantity) AS units_on_order
  FROM `${GCP_PROJECT_ID}.${PIPELINE_ENV}_gold.open_orders`
  GROUP BY 1, 2, 3
),
days AS (
  SELECT p.as_of_date, p.store_id, p.item_id, p.on_hand_end, p.lost_sales_units, p.overdue_units,
         r.action, r.order_units, r.network_action, r.guard_changed, r.overstock_rule,
         a.units_on_order, a.next_expected_arrival,
         DATE_DIFF(a.next_expected_arrival, p.as_of_date, DAY) AS days_to_next_delivery
  FROM `${GCP_PROJECT_ID}.${PIPELINE_ENV}_gold.inventory_position` p
  JOIN `${GCP_PROJECT_ID}.${PIPELINE_ENV}_gold.reorder_recommendations` r USING (as_of_date, store_id, item_id)
  LEFT JOIN next_arrival a USING (as_of_date, store_id, item_id)
  WHERE p.as_of_date >= DATE_SUB((SELECT MAX(as_of_date) FROM `${GCP_PROJECT_ID}.${PIPELINE_ENV}_gold.inventory_position`), INTERVAL 14 DAY)
)
SELECT
  as_of_date,
  COUNTIF(on_hand_end = 0)                                             AS empty_shelves,
  COUNTIF(on_hand_end = 0 AND order_units = 0)                         AS empty_and_no_order,
  COUNTIF(on_hand_end = 0 AND order_units = 0 AND overstock_rule)      AS blocked_by_overstock_rule,
  COUNTIF(on_hand_end = 0 AND order_units = 0 AND overdue_units > 0)   AS waiting_on_late_orders,
  -- The gap the new rule targets: next delivery is more than 3 days away (domestic lead time).
  COUNTIF(on_hand_end = 0 AND order_units = 0 AND days_to_next_delivery > 3) AS gap_rule_would_order,
  SUM(IF(on_hand_end = 0, lost_sales_units, 0))                        AS lost_units_on_empty_shelves
FROM days
GROUP BY as_of_date
ORDER BY as_of_date;
