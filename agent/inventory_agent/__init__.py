"""LangGraph inventory agent ("Ask the inventory agent").

    config.py      settings from environment variables
    mcp_client.py  connects to the MCP server (Cloud Run, local, or fake stdio)
    prompts.py     system prompt and the daily-briefing prompt
    graph.py       the LangGraph state machine (guardrail -> agent <-> tools)
    runner.py      ask() / daily_briefing(): run the graph, return answer + trajectory
    cli.py         command line: python -m inventory_agent.cli "question"
"""
