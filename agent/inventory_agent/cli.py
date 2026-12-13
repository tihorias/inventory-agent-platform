"""Ask the inventory agent from the command line.

    python -m inventory_agent.cli "Should CA_1 reorder FOODS_3_090?"
    python -m inventory_agent.cli --briefing
    python -m inventory_agent.cli --show-tools "..."     # print the trajectory too
"""

from __future__ import annotations

import argparse
import asyncio

from .config import AgentConfig
from .runner import ask, daily_briefing


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question", nargs="?", help="what to ask")
    parser.add_argument("--briefing", action="store_true", help="generate the daily briefing")
    parser.add_argument("--show-tools", action="store_true", help="print the tool calls")
    args = parser.parse_args()
    if not args.question and not args.briefing:
        parser.error("ask a question or use --briefing")

    cfg = AgentConfig()
    result = asyncio.run(daily_briefing(cfg) if args.briefing else ask(args.question, cfg))
    print(result.answer)
    if args.show_tools:
        print("\n--- tool calls ---")
        for t in result.tool_calls:
            print(f"{'x' if t.error else '-'} {t.name}({t.args})")
        print(f"({result.latency_seconds}s, model {result.model}, MCP {cfg.mcp_url})")


if __name__ == "__main__":
    main()
