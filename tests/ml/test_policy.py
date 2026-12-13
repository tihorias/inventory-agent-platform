"""The ported DQN policy must decide exactly like the original project.

policy_golden.json was produced by running the ORIGINAL
inventory_core.agent.recommend() on 40 random states (all three disruption
scenarios). If someone changes the state features, the guard or the weights,
these tests fail.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from inventory_ml.policy import QNetwork, recommend

CASES = json.loads((Path(__file__).parent / "fixtures" / "policy_golden.json").read_text())


@pytest.fixture(scope="module")
def network():
    return QNetwork()


def test_network_shape(network):
    assert network.version == "v4b-seed3"
    assert network.q_values(np.zeros(12)).shape == (7,)
    assert network.guard_window_days == 5


@pytest.mark.parametrize("case", CASES, ids=lambda c: f"{c['scenario']}-{c['on_hand']}")
def test_matches_original(network, case):
    rec = recommend(network, case["on_hand"], case["pipeline"], case["forecast"],
                    days_elapsed=0, scenario=case["scenario"],
                    arriving_within_window=case["arriving"])
    assert rec.action_id == case["action_id"]
    assert rec.order_units == case["order_units"]
    np.testing.assert_allclose(rec.q_values, case["q_values"], atol=1e-3)


def test_guard_blocks_waiting_when_stock_runs_out(network):
    # 0 on hand, nothing on order, 10/day demand: "do nothing" must be blocked.
    rec = recommend(network, 0, 0, [10.0] * 28)
    assert rec.blocked[0] is True
    assert rec.supplier == "domestic" and rec.order_units > 0


def test_plenty_of_stock_means_no_order(network):
    rec = recommend(network, 200, 0, [2.0] * 28)
    assert rec.action == "Do nothing" and rec.order_units == 0


def test_overstock_rule_overrides_out_of_distribution_orders(network):
    # 500 days of cover is far outside training; the raw network orders anyway.
    raw = recommend(network, 1000, 0, [2.0] * 28)
    assert raw.order_units > 0
    ruled = recommend(network, 1000, 0, [2.0] * 28, max_cover_days=28)
    assert ruled.action == "Do nothing" and ruled.overstock_rule
    assert not ruled.guard_changed


def test_guard_beats_overstock_rule(network):
    # 2 on hand, 700 units on a far-away offshore order: lots of "cover" on paper,
    # but the shelf empties tomorrow. The guard must still force a domestic order.
    rec = recommend(network, 2, 700, [25.0] * 28, arriving_within_window=0, max_cover_days=28)
    assert rec.blocked[0] and not rec.overstock_rule
    assert rec.supplier == "domestic" and rec.order_units > 0
