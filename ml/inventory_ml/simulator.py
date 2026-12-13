"""Supply-chain simulator, copied unchanged from the project notebook (Phases 2-4).

Only the dashboard wrapper at the bottom of this file is new. It lets the
dashboard set the starting stock and, for backtests, replay actual sales
instead of simulated demand.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

@dataclass
class SupplierConfig:
    name: str
    source_type: str
    unit_cost: float
    transport_cost_per_unit: float
    lead_time_mean: float
    lead_time_std: float
    max_order_qty: int
    reliability: float
    port_exposure: float = 0.0

SUPPLIERS = {
    'domestic': SupplierConfig(
        name='Domestic Supplier',
        source_type='domestic',
        unit_cost=8.50,
        transport_cost_per_unit=0.65,
        lead_time_mean=3.0,
        lead_time_std=1.0,
        max_order_qty=500,
        reliability=0.96,
        port_exposure=0.0
    ),
    'offshore': SupplierConfig(
        name='Offshore Supplier',
        source_type='offshore',
        unit_cost=7.20,
        transport_cost_per_unit=1.10,
        lead_time_mean=18.0,
        lead_time_std=4.0,
        max_order_qty=1200,
        reliability=0.90,
        port_exposure=1.0
    )
}

# Simulation cost assumptions
HOLDING_COST_PER_UNIT_DAY = 0.025
STOCKOUT_COST_PER_UNIT = 30.0  # service-protection penalty; validate with sensitivity analysis
ORDER_FIXED_COST = 35.0
EXPEDITE_COST_PER_UNIT = 2.50
INITIAL_COVERAGE_DAYS = 7
REVIEW_PERIOD_DAYS = 1


# DQN environment settings. These values are configurable simulation assumptions.
DQN_ACTIONS = {
    0: {'supplier': None,       'quantity_days': 0,  'label': 'Do nothing'},
    1: {'supplier': 'domestic', 'quantity_days': 3,  'label': 'Small domestic order'},
    2: {'supplier': 'domestic', 'quantity_days': 7,  'label': 'Medium domestic order'},
    3: {'supplier': 'domestic', 'quantity_days': 14, 'label': 'Large domestic order'},
    4: {'supplier': 'offshore', 'quantity_days': 3,  'label': 'Small offshore order'},
    5: {'supplier': 'offshore', 'quantity_days': 7,  'label': 'Medium offshore order'},
    6: {'supplier': 'offshore', 'quantity_days': 14, 'label': 'Large offshore order'}
}

DQN_STATE_FEATURES = [
    'on_hand_cover_14d',
    'pipeline_cover_28d',
    'inventory_position_cover_28d',
    'today_forecast_scaled',
    'next_7d_forecast_scaled',
    'next_14d_forecast_scaled',
    'days_remaining_scaled',
    'disruption_severity',
    'domestic_lead_time_scaled',
    'offshore_lead_time_scaled',
    'domestic_reliability',
    'offshore_reliability'
]

DISRUPTION_SEVERITY = {'normal': 0.0, 'moderate': 0.5, 'severe': 1.0}

# Phase 4 environment configuration must exist before the class is defined.
# Additional Phase 3 / Phase 4 configuration
SALVAGE_VALUE_FRACTION = 0.50  # illustrative recovery value of remaining stock
DAILY_SUPPLIER_CAPACITY = {
    'domestic': SUPPLIERS['domestic'].max_order_qty,
    'offshore': SUPPLIERS['offshore'].max_order_qty
}

# Corrected DQN inventory environment
class DQNInventoryEnvironment:
    def __init__(
        self, forecast_df, suppliers=None, disruption_level='normal',
        seed=42, initial_coverage_days=7, reward_scale=100.0,
        salvage_fraction=None,
        daily_supplier_capacity=None
    ):
        required = {'item_id', 'date', 'forecast_demand'}
        missing = required - set(forecast_df.columns)
        if missing:
            raise ValueError(f'forecast_df is missing columns: {sorted(missing)}')

        self.forecast_df = forecast_df.copy()
        self.forecast_df['date'] = pd.to_datetime(self.forecast_df['date'])
        self.forecast_df['forecast_demand'] = (
            pd.to_numeric(self.forecast_df['forecast_demand'], errors='coerce')
            .fillna(0).clip(lower=0)
        )
        self.suppliers = suppliers or SUPPLIERS
        self.disruption_level = disruption_level
        if disruption_level not in DISRUPTION_SEVERITY:
            raise ValueError(f'Unknown disruption level: {disruption_level}')

        self.seed = seed
        self.rng_demand = np.random.default_rng(seed + 101)
        self.rng_logistics = np.random.default_rng(seed + 202)
        self.initial_coverage_days = initial_coverage_days
        self.reward_scale = float(reward_scale)
        self.salvage_fraction = float(SALVAGE_VALUE_FRACTION if salvage_fraction is None else salvage_fraction)
        self.daily_supplier_capacity = daily_supplier_capacity or DAILY_SUPPLIER_CAPACITY.copy()
        self.items = sorted(self.forecast_df['item_id'].unique())
        self.forecast_by_item = {
            item: group.sort_values('date').set_index('date')['forecast_demand']
            for item, group in self.forecast_df.groupby('item_id')
        }
        self.item_id = None
        self.forecast_series = None
        self.dates = None
        self.day_index = 0
        self.on_hand = 0
        self.pipeline = []
        self.episode_records = []
        self.done = True
        self.realized_demand_path = None
        self.daily_capacity_used = {'domestic': 0, 'offshore': 0}
        self.terminal_credit = 0.0

    def _avg_daily(self):
        return max(float(self.forecast_series.mean()), 0.1)

    def _receive_due_shipments(self):
        due = [p for p in self.pipeline if p['arrival_index'] <= self.day_index]
        self.pipeline = [p for p in self.pipeline if p['arrival_index'] > self.day_index]
        received = sum(p['quantity'] for p in due)
        self.on_hand += received
        return received

    def _observation(self):
        today_fc = float(self.forecast_series.iloc[self.day_index])
        next7 = self.forecast_series.iloc[self.day_index:min(self.day_index + 7, len(self.forecast_series))]
        avg7 = max(float(next7.mean()) if len(next7) else 0.0, 0.1)
        next14 = self.forecast_series.iloc[self.day_index:min(self.day_index + 14, len(self.forecast_series))]
        avg14 = max(float(next14.mean()) if len(next14) else 0.0, 0.1)
        scale = max(self._avg_daily(), 1.0)
        pipeline_units = sum(p['quantity'] for p in self.pipeline)
        inventory_position = self.on_hand + pipeline_units
        remaining = len(self.forecast_series) - self.day_index
        return np.nan_to_num(np.array([
            self.on_hand / (scale * 14),
            pipeline_units / (scale * 28),
            inventory_position / (scale * 28),
            today_fc / scale,
            avg7 / scale,
            avg14 / scale,
            remaining / max(len(self.forecast_series), 1),
            DISRUPTION_SEVERITY[self.disruption_level],
            self.suppliers['domestic'].lead_time_mean / 30,
            self.suppliers['offshore'].lead_time_mean / 30,
            self.suppliers['domestic'].reliability,
            self.suppliers['offshore'].reliability
        ], dtype=np.float32), nan=0.0, posinf=1.0, neginf=0.0)

    def reset(self, item_id=None, seed=None):
        if seed is not None:
            self.seed = int(seed)
        self.rng_demand = np.random.default_rng(self.seed + 101)
        self.rng_logistics = np.random.default_rng(self.seed + 202)

        if item_id is None:
            self.item_id = str(self.rng_demand.choice(self.items))
        else:
            if item_id not in self.forecast_by_item:
                raise KeyError(f'Unknown item_id: {item_id}')
            self.item_id = item_id

        self.forecast_series = self.forecast_by_item[self.item_id].copy()
        self.horizon = len(self.forecast_series)  # number of simulated forecast days
        self.dates = list(self.forecast_series.index)
        self.day_index = 0
        self.on_hand = int(np.ceil(max(float(self.forecast_series.mean()), 0) * self.initial_coverage_days))
        self.pipeline = []
        self.episode_records = []
        self.daily_capacity_used = {'domestic': 0, 'offshore': 0}
        self.terminal_credit = 0.0

        # Fixed exogenous demand path: same product + seed => same demand in all policy runs.
        self.realized_demand_path = self.rng_demand.poisson(
            self.forecast_series.to_numpy(dtype=float).clip(min=0)
        ).astype(int)
        self.done = False
        return self._observation(), {
            'item_id': self.item_id,
            'horizon_days': len(self.forecast_series),
            'initial_inventory': self.on_hand,
            'disruption_level': self.disruption_level,
            'seed': self.seed
        }

    def _event_rng(self, supplier_key, event_code):
        """Return a reproducible RNG for one exogenous supplier/day event.

        Using separate streams for lead time, disruption and reliability means
        that a policy placing fewer orders does not shift the random events seen
        on later days. For the same seed, day and supplier, policies see the same
        underlying event draw.
        """
        supplier_code = 0 if supplier_key == 'domestic' else 1
        sequence = np.random.SeedSequence([
            int(self.seed), int(self.day_index), supplier_code, int(event_code)
        ])
        return np.random.default_rng(sequence)

    def _sample_disruption_delay(self, supplier_key):
        event_rng = self._event_rng(supplier_key, event_code=2)
        if supplier_key == 'offshore':
            probability = {'normal': .10, 'moderate': .30, 'severe': .60}[self.disruption_level]
            max_extra = {'normal': 3, 'moderate': 7, 'severe': 14}[self.disruption_level]
            if event_rng.random() < probability:
                return int(event_rng.integers(2, max_extra + 1))
        else:
            probability = {'normal': .04, 'moderate': .12, 'severe': .25}[self.disruption_level]
            max_extra = {'normal': 2, 'moderate': 4, 'severe': 7}[self.disruption_level]
            if event_rng.random() < probability:
                return int(event_rng.integers(1, max_extra + 1))
        return 0

    def step(self, action):
        if self.done:
            raise RuntimeError('Episode is complete. Call reset() before step().')
        if int(action) not in DQN_ACTIONS:
            raise ValueError(f'Action must be an integer from 0 to {len(DQN_ACTIONS)-1}.')

        action = int(action)
        # Reset supplier capacity at the start of every simulated day.
        # The prior implementation accumulated usage across the whole episode.
        self.daily_capacity_used = {'domestic': 0, 'offshore': 0}
        today = pd.Timestamp(self.dates[self.day_index])
        received = self._receive_due_shipments()
        spec = DQN_ACTIONS[action]
        supplier_key = spec['supplier']

        order_qty = 0
        purchase_cost = transport_cost = fixed_cost = expedite_cost = 0.0
        lead_time = disruption_delay = 0
        arrival_date = None
        capacity_rejected_qty = 0

        if supplier_key is not None:
            supplier = self.suppliers[supplier_key]
            requested_qty = int(np.ceil(self._avg_daily() * spec['quantity_days']))
            remaining_capacity = max(
                0, self.daily_supplier_capacity[supplier_key] -
                self.daily_capacity_used[supplier_key]
            )
            order_qty = min(requested_qty, supplier.max_order_qty, remaining_capacity)
            capacity_rejected_qty = max(0, requested_qty - order_qty)

            if order_qty > 0:
                self.daily_capacity_used[supplier_key] += order_qty
                lead_rng = self._event_rng(supplier_key, event_code=1)
                lead_time = max(1, int(round(lead_rng.normal(
                    supplier.lead_time_mean, supplier.lead_time_std
                ))))
                disruption_delay = self._sample_disruption_delay(supplier_key)
                reliability_rng = self._event_rng(supplier_key, event_code=3)
                reliability_failure = reliability_rng.random() > supplier.reliability
                if reliability_failure:
                    disruption_delay += int(reliability_rng.integers(3, 8))

                arrival_index = self.day_index + lead_time + disruption_delay
                arrival_date = self.dates[arrival_index] if arrival_index < len(self.dates) else None
                self.pipeline.append({
                    'quantity': order_qty,
                    'arrival_index': arrival_index,
                    'supplier': supplier_key,
                    'unit_cost': supplier.unit_cost
                })

                purchase_cost = order_qty * supplier.unit_cost
                transport_cost = order_qty * supplier.transport_cost_per_unit
                fixed_cost = ORDER_FIXED_COST
                if supplier_key == 'domestic' and self.on_hand <= self._avg_daily():
                    expedite_cost = order_qty * EXPEDITE_COST_PER_UNIT

        forecast_demand = float(self.forecast_series.iloc[self.day_index])
        realized_demand = int(self.realized_demand_path[self.day_index])
        opening_inventory = self.on_hand
        fulfilled = min(self.on_hand, realized_demand)
        lost_sales = max(0, realized_demand - fulfilled)
        self.on_hand -= fulfilled

        holding_cost = self.on_hand * HOLDING_COST_PER_UNIT_DAY
        stockout_cost = lost_sales * STOCKOUT_COST_PER_UNIT
        operating_cost = (
            purchase_cost + transport_cost + fixed_cost + expedite_cost +
            holding_cost + stockout_cost
        )

        self.day_index += 1
        terminated = self.day_index >= len(self.forecast_series)
        terminal_credit = 0.0

        if terminated:
            # Residual value includes on-hand stock and shipments still in transit.
            on_hand_credit = self.on_hand * self.salvage_fraction * self._weighted_unit_cost()
            pipeline_credit = sum(
                p['quantity'] * self.salvage_fraction * p['unit_cost']
                for p in self.pipeline
            )
            terminal_credit = on_hand_credit + pipeline_credit
            self.terminal_credit = terminal_credit

        net_cost = operating_cost - terminal_credit
        reward = -net_cost / self.reward_scale
        self.done = terminated

        record = {
            'date': today, 'item_id': self.item_id, 'action': action,
            'action_label': spec['label'], 'supplier': supplier_key or 'none',
            'order_quantity': order_qty, 'capacity_rejected_quantity': capacity_rejected_qty,
            'arrival_date': arrival_date, 'lead_time_days': lead_time,
            'disruption_delay_days': disruption_delay,
            'received_quantity': received, 'forecast_demand': forecast_demand,
            'realized_demand': realized_demand, 'opening_inventory': opening_inventory,
            'fulfilled_demand': fulfilled, 'lost_sales': lost_sales,
            'closing_inventory': self.on_hand,
            'pipeline_units_end_of_day': sum(p['quantity'] for p in self.pipeline),
            'purchase_cost': purchase_cost, 'transport_cost': transport_cost,
            'fixed_order_cost': fixed_cost, 'expedite_cost': expedite_cost,
            'holding_cost': holding_cost, 'stockout_cost': stockout_cost,
            'terminal_credit': terminal_credit, 'total_cost': operating_cost,
            'net_cost_after_terminal_credit': net_cost, 'reward': reward
        }
        self.episode_records.append(record)

        next_obs = np.zeros(len(DQN_STATE_FEATURES), dtype=np.float32) if terminated else self._observation()
        info = {
            'item_id': self.item_id, 'date': str(today.date()),
            'action_label': spec['label'], 'order_quantity': order_qty,
            'capacity_rejected_quantity': capacity_rejected_qty,
            'received_quantity': received, 'realized_demand': realized_demand,
            'fulfilled_demand': fulfilled, 'lost_sales': lost_sales,
            'total_cost': operating_cost, 'terminal_credit': terminal_credit,
            'net_cost': net_cost
        }
        return next_obs, float(reward), terminated, info

    def _weighted_unit_cost(self):
        # Use a conservative domestic replacement-cost proxy for residual on-hand units.
        return self.suppliers['domestic'].unit_cost

    def episode_dataframe(self):
        return pd.DataFrame(self.episode_records)

    def episode_summary(self):
        df = self.episode_dataframe()
        if df.empty:
            return {}
        demand = int(df['realized_demand'].sum())
        fulfilled = int(df['fulfilled_demand'].sum())
        return {
            'item_id': self.item_id,
            'days_simulated': len(df),
            'total_demand': demand,
            'fulfilled_demand': fulfilled,
            'lost_sales': int(df['lost_sales'].sum()),
            'fill_rate': fulfilled / demand if demand else 1.0,
            'stockout_days': int((df['lost_sales'] > 0).sum()),
            'orders_placed': int((df['order_quantity'] > 0).sum()),
            'ending_on_hand': int(self.on_hand),
            'ending_pipeline_units': int(sum(p['quantity'] for p in self.pipeline)),
            'terminal_credit': float(df['terminal_credit'].sum()),
            'total_operating_cost': float(df['total_cost'].sum()),
            'net_cost_after_terminal_credit': float(df['net_cost_after_terminal_credit'].sum()),
            'cumulative_reward': float(df['reward'].sum())
        }

def fixed_reorder_policy_action(env):
    avg_daily = env._avg_daily()
    pipeline_units = sum(p['quantity'] for p in env.pipeline)
    inventory_position = env.on_hand + pipeline_units
    days_cover = inventory_position / max(avg_daily, 0.1)

    if days_cover >= 7:
        return 0

    target_units = int(np.ceil(avg_daily * 14))
    required_qty = max(0, target_units - inventory_position)
    if required_qty <= 0:
        return 0

    supplier = 'domestic' if days_cover <= 3 else 'offshore'
    required_days = required_qty / max(avg_daily, 0.1)
    bands = [(3, 1), (7, 2), (14, 3)]
    chosen_band = min(bands, key=lambda pair: abs(pair[0] - required_days))[1]
    return chosen_band if supplier == 'domestic' else chosen_band + 3


class DashboardEnvironment(DQNInventoryEnvironment):
    """Notebook environment with two dashboard options.

    demand_path: if given, these units are used as daily demand instead of a
        Poisson draw around the forecast (used to replay actual sales).
    initial_coverage_days: days of average forecast demand on hand at the start.
    """

    def reset(self, item_id=None, seed=None, demand_path=None):
        observation, info = super().reset(item_id=item_id, seed=seed)
        if demand_path is not None:
            path = np.asarray(demand_path, dtype=float)
            if len(path) != len(self.forecast_series):
                raise ValueError("demand_path must match the forecast horizon")
            self.realized_demand_path = np.clip(np.round(path), 0, None).astype(int)
        return observation, info
