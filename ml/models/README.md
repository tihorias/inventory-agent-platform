# Model artifacts (version 1)

| File | What it is |
|---|---|
| `dqn_v4_weights.npz` | DQN replenishment policy, 12-128-128-7 network, NumPy arrays `w0..w2`, `b0..b2` (V4b, seed 3) |
| `dqn_v4_metadata.json` | State features, action meanings, supplier settings, lead-time guard settings |
| `lgbm_demand_v1.txt` | LightGBM demand model in **native text format** (converted from the notebook's pickle) |
| `lgbm_demand_v1.json` | Training notes and feature list for the demand model |

These come from the Inventory Optimization Agent project. They are the
starting versions: the weekly retraining DAG (Day 3) writes new LightGBM
versions to the models bucket and registers them in Vertex AI Model Registry.

Why not the pickle? A pickled `LGBMRegressor` only loads with the exact
lightgbm + scikit-learn versions that saved it. The text format loads in any
recent LightGBM and keeps the categorical mappings, so the Airflow workers,
the MCP server and Cloud Run can all use it without pinning scikit-learn.
