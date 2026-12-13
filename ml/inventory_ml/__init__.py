"""inventory_ml: the ML pieces of the platform, shared by Airflow, the MCP
server and the agent.

    policy.py     trained DQN replenishment policy + lead-time guard
    forecast.py   28-day LightGBM demand forecasts for all series at once
    inventory.py  daily inventory simulation driven by real M5 sales
    simulator.py  the notebook's supply-chain environment (unchanged copy)
"""
