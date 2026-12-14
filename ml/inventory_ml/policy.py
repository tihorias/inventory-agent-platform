"""The trained DQN replenishment policy and its lead-time guard.

This is a port of `inventory_core/agent.py` from the Inventory Optimization
Agent project. The decision logic is unchanged on purpose: the same state,
weights and guard give the same recommendation as the deployed dashboard
(tests/ml/test_policy.py checks this against the original code).

How a recommendation is made
----------------------------
1. Build the 12-feature state from on-hand stock, open orders and a 28-day
   demand forecast (`simulator.DQNInventoryEnvironment._observation`).
2. Run the 12-128-128-7 network (plain NumPy, no deep-learning framework
   needed at serving time) to get one Q-value per action.
3. The LEAD-TIME GUARD blocks actions that would risk a stockout before the
   chosen supplier's stock can land (e.g. "do nothing" when stock + soon-to-
   arrive orders don't cover the next 5 days). The best UNBLOCKED action wins.
4. Order size = ceil(average daily forecast x quantity_days), capped at the
   supplier's maximum order quantity.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .simulator import DQN_ACTIONS, SUPPLIERS, DashboardEnvironment, fixed_reorder_policy_action

DEFAULT_MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
OFFSHORE_ACTIONS = [a for a, spec in DQN_ACTIONS.items() if spec["supplier"] == "offshore"]


class QNetwork:
    """Forward pass of the exported 12-128-128-7 network (ReLU hidden layers)."""

    def __init__(self, model_dir: str | Path = DEFAULT_MODEL_DIR):
        model_dir = Path(model_dir)
        weights = np.load(model_dir / "dqn_v4_weights.npz")
        self.metadata = json.loads((model_dir / "dqn_v4_metadata.json").read_text())
        count = int(self.metadata["layer_count"])
        # Weights are stored as (out, in), so a layer is  W @ x + b.
        self.layers = [
            (weights[f"w{i}"].astype(np.float32), weights[f"b{i}"].astype(np.float32))
            for i in range(count)
        ]
        guard = self.metadata.get("lead_time_guard", {})
        self.guard_safety_days = float(guard.get("safety_days", 2))
        # The guard looks `window_days` ahead; the extra buffer on top of the
        # domestic lead time is what the notebook calls buffer_days.
        self.guard_buffer_days = int(guard.get("window_days", 5)) - int(
            SUPPLIERS["domestic"].lead_time_mean
        )

    @property
    def version(self) -> str:
        return self.metadata.get("model_version", "unknown")

    @property
    def guard_window_days(self) -> int:
        return int(SUPPLIERS["domestic"].lead_time_mean) + self.guard_buffer_days

    def q_values(self, state) -> np.ndarray:
        x = np.asarray(state, dtype=np.float32)
        for i, (w, b) in enumerate(self.layers):
            x = w @ x + b
            if i < len(self.layers) - 1:
                x = np.maximum(x, 0.0)  # ReLU on hidden layers only
        return x


def lead_time_guard_mask(env, buffer_days=2, safety_days=2.0, block_late_offshore=True):
    """Actions blocked by the guard (True = blocked). Same rule as the notebook."""
    t = env.day_index
    horizon = len(env.forecast_series)
    avg_daily = env._avg_daily()
    for shipment in env.pipeline:
        if "expected_arrival" not in shipment:
            shipment["expected_arrival"] = (t - 1) + env.suppliers[shipment["supplier"]].lead_time_mean
    window = int(env.suppliers["domestic"].lead_time_mean) + buffer_days
    forecast = env.forecast_series.to_numpy(dtype=float)
    # Demand expected before a domestic order could land, plus a safety margin.
    need = forecast[t:min(t + window, horizon)].sum() + safety_days * avg_daily
    inbound = sum(
        s["quantity"] for s in env.pipeline if max(s["expected_arrival"], t) < t + window
    )

    mask = np.zeros(len(DQN_ACTIONS), dtype=bool)
    reasons: list[str] = []
    env.guard_detail = {
        "need": float(need), "inbound": float(inbound), "window": int(window),
        "on_hand": float(env.on_hand),
    }
    if block_late_offshore and t + env.suppliers["offshore"].lead_time_mean >= horizon:
        mask[OFFSHORE_ACTIONS] = True
        reasons.append("offshore would arrive after the horizon")
    if env.on_hand + inbound < need:
        # Waiting or ordering offshore (18 days) can't prevent a stockout.
        mask[[0] + OFFSHORE_ACTIONS] = True
        reasons.append("stock may run out before offshore supply lands")
    return mask, reasons


@dataclass
class Recommendation:
    """One policy decision, in a shape that is easy to store and to explain."""

    action_id: int
    action: str
    supplier: str
    order_units: int
    network_action: str
    guard_changed: bool
    guard_reasons: list[str]
    q_values: list[float]
    blocked: list[bool]
    state: list[float]
    baseline_action: str = ""
    baseline_units: int = 0
    guard_detail: dict = field(default_factory=dict)
    overstock_rule: bool = False

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def _build_env(on_hand, pipeline, forecast_28d, days_elapsed, scenario,
               arriving_within_window, window, suppliers=None):
    """An environment positioned at the decision day with the given stock."""
    forecast = np.asarray(forecast_28d, dtype=float)
    frame = pd.DataFrame({
        "item_id": "item",
        "date": pd.date_range("2000-01-01", periods=len(forecast)),
        "forecast_demand": forecast,
    })
    env = DashboardEnvironment(frame, suppliers=suppliers, disruption_level=scenario, seed=0)
    env.reset(item_id="item", seed=0)
    env.day_index = int(days_elapsed)
    env.on_hand = int(on_hand)
    arriving = min(max(float(arriving_within_window), 0.0), float(pipeline))
    env.pipeline = []
    # The policy only needs to know HOW MUCH is on order and WHETHER it lands
    # inside the guard window, so open orders are summarised into two lots.
    if arriving > 0:
        env.pipeline.append({
            "quantity": arriving, "arrival_index": env.day_index + 1, "supplier": "domestic",
            "unit_cost": SUPPLIERS["domestic"].unit_cost, "expected_arrival": env.day_index + 1,
        })
    if pipeline - arriving > 0:
        later = env.day_index + window + 10
        env.pipeline.append({
            "quantity": pipeline - arriving, "arrival_index": later, "supplier": "offshore",
            "unit_cost": SUPPLIERS["offshore"].unit_cost, "expected_arrival": later,
        })
    return env


def order_units(env, action_id: int) -> int:
    spec = DQN_ACTIONS[action_id]
    if not spec["supplier"]:
        return 0
    return min(int(np.ceil(env._avg_daily() * spec["quantity_days"])),
               env.suppliers[spec["supplier"]].max_order_qty)


def recommend(network: QNetwork, on_hand, pipeline, forecast_28d, days_elapsed=0,
              scenario="normal", arriving_within_window=0.0,
              max_cover_days: float | None = None,
              suppliers: dict | None = None,
              days_to_next_arrival: float | None = None,
              gap_rule: bool = False) -> Recommendation:
    """One recommendation from a planner-supplied state.

    on_hand:                units in the store now
    pipeline:               units already ordered but not yet received
    forecast_28d:           daily demand forecast for the next 28 days
    days_elapsed:           decision day within the 28-day horizon. The
                            platform re-plans every day on a ROLLING horizon,
                            so it always passes 0.
    scenario:               supply disruption level: normal / moderate / severe
    arriving_within_window: part of `pipeline` expected inside the guard window
    max_cover_days:         optional OVERSTOCK RULE. The network was trained on
                            states near 7 days of cover; far outside that it can
                            behave oddly (e.g. ordering more with 500 days of
                            stock). When stock + open orders already cover this
                            many days AND the guard says waiting is safe, the
                            platform overrides to "Do nothing".
                            None (the default) reproduces the original policy.
    suppliers:              optional {"domestic": SupplierConfig, "offshore": ...}
                            overriding the defaults (e.g. a planner changed a
                            supplier's lead time). Lead times and reliability
                            are part of the DQN's state, so the decision adapts.
    days_to_next_arrival:   days until the earliest open order is expected
                            (None = nothing on order). Only used by gap_rule.
    gap_rule:               optional GAP RULE (Day 4, off by default). The guard
                            compares totals over its window, so a shipment due
                            on day 5 "covers" demand on days 1-4 that it can't
                            actually serve. When stock runs out before the next
                            delivery AND a domestic order would land first, and
                            the decision so far orders nothing domestic, place
                            a small domestic order to bridge the gap.
    """
    env = _build_env(on_hand, pipeline, forecast_28d, days_elapsed, scenario,
                     arriving_within_window, network.guard_window_days, suppliers)
    state = env._observation()
    q = network.q_values(state)
    mask, reasons = lead_time_guard_mask(env, network.guard_buffer_days, network.guard_safety_days)
    action = int(np.argmax(np.where(mask, -np.inf, q)))
    best_raw = int(np.argmax(q))

    overstock = False
    if max_cover_days is not None and not mask[0]:
        # Only when waiting is SAFE: if the guard blocked "Do nothing" (stock
        # runs out before open orders land), the guard wins - far-away
        # offshore orders count toward cover but can't fill tomorrow's shelf.
        cover = (on_hand + pipeline) / max(env._avg_daily(), 0.1)
        if cover >= max_cover_days and action != 0:
            action, overstock = 0, True
            reasons = reasons + [f"overstock rule: stock + orders cover {cover:.0f} days"]

    gap = False
    if gap_rule and days_to_next_arrival is not None and DQN_ACTIONS[action]["supplier"] != "domestic":
        cover = on_hand / max(env._avg_daily(), 0.1)
        domestic_lead = float(env.suppliers["domestic"].lead_time_mean)
        if cover < days_to_next_arrival and domestic_lead < days_to_next_arrival:
            action, gap, overstock = 1, True, False
            reasons = reasons + [f"gap rule: stock lasts {cover:.1f} days, next delivery in "
                                 f"{days_to_next_arrival:.0f}; a domestic order ({domestic_lead:.0f} days) lands first"]

    # The rule-based policy from the notebook, for side-by-side comparison.
    baseline = int(fixed_reorder_policy_action(env))

    return Recommendation(
        action_id=action,
        action=DQN_ACTIONS[action]["label"],
        supplier=DQN_ACTIONS[action]["supplier"] or "none",
        order_units=order_units(env, action),
        network_action=DQN_ACTIONS[best_raw]["label"],
        guard_changed=(action != best_raw and not overstock) or gap,
        guard_reasons=reasons,
        q_values=[round(float(v), 4) for v in q],
        blocked=[bool(b) for b in mask],
        state=[round(float(v), 4) for v in state],
        baseline_action=DQN_ACTIONS[baseline]["label"],
        baseline_units=order_units(env, baseline),
        guard_detail=dict(env.guard_detail),
        overstock_rule=overstock,
    )
