"""Run the agent and return the answer together with its trajectory.

The trajectory (every tool call, its arguments and whether it errored) is
what the evals grade and what the dashboard shows under "How I got this".
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import asdict, dataclass, field

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from .config import AgentConfig
from .graph import build_graph, build_llm
from .mcp_client import load_tools
from .prompts import BRIEFING_PROMPT


# Keep whole tool outputs (the evals parse them as JSON; a cut-off JSON can't
# be parsed). 28-day forecasts are ~5 KB; this cap only guards against huge ones.
MAX_TOOL_OUTPUT = 50_000


@dataclass
class ToolCall:
    name: str
    args: dict
    error: bool = False
    output: str = ""  # truncated tool output (for grounding checks)


@dataclass
class AgentResult:
    answer: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    latency_seconds: float = 0.0
    model: str = ""
    blocked: bool = False

    @property
    def tools_used(self) -> list[str]:
        return [t.name for t in self.tool_calls]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["tools_used"] = self.tools_used
        return d


def _text(content) -> str:
    """Gemini can return content as a list of parts; join the text parts."""
    if isinstance(content, str):
        return content
    parts = []
    for p in content or []:
        if isinstance(p, str):
            parts.append(p)
        elif isinstance(p, dict) and p.get("type") == "text":
            parts.append(p.get("text", ""))
    return "".join(parts)


def _trajectory(messages) -> list[ToolCall]:
    outputs = {m.tool_call_id: m for m in messages if isinstance(m, ToolMessage)}
    calls = []
    for m in messages:
        if isinstance(m, AIMessage):
            for tc in m.tool_calls:
                out = outputs.get(tc["id"])
                calls.append(ToolCall(
                    name=tc["name"], args=tc.get("args", {}),
                    error=bool(out is not None and getattr(out, "status", "") == "error"),
                    output=_text(out.content)[:MAX_TOOL_OUTPUT] if out is not None else "",
                ))
    return calls


async def ask(question: str, cfg: AgentConfig | None = None, history: list | None = None,
              llm=None, tools=None) -> AgentResult:
    """Answer one question. `history` is an optional list of prior
    HumanMessage/AIMessage turns (the dashboard chat passes it)."""
    cfg = cfg or AgentConfig()
    tools = tools if tools is not None else await load_tools(cfg)
    graph = build_graph(llm or build_llm(cfg), tools, cfg)
    start = time.perf_counter()
    state = await graph.ainvoke(
        {"messages": [*(history or []), HumanMessage(question)], "tool_calls_made": 0, "blocked": False},
        config={"recursion_limit": cfg.recursion_limit},
    )
    messages = state["messages"]
    return AgentResult(
        answer=_text(messages[-1].content).strip(),
        tool_calls=_trajectory(messages[len(history or []):]),
        latency_seconds=round(time.perf_counter() - start, 2),
        model=cfg.model,
        blocked=bool(state.get("blocked")),
    )


async def daily_briefing(cfg: AgentConfig | None = None) -> AgentResult:
    return await ask(BRIEFING_PROMPT, cfg)


def ask_sync(question: str, cfg: AgentConfig | None = None) -> AgentResult:
    return asyncio.run(ask(question, cfg))


def dumps(result: AgentResult) -> str:
    return json.dumps(result.to_dict(), indent=2, default=str)
