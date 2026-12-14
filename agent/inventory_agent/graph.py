"""The agent as an explicit LangGraph state machine.

                 ┌────────────┐  blocked   ┌─────┐
    question ──> │ guardrail  │ ─────────> │ END │
                 └─────┬──────┘            └─────┘
                       │ ok                   ^
                       v                      │ no tool calls (final answer)
                 ┌────────────┐ ──────────────┘
                 │   agent    │  Gemini decides: answer, or call tools
                 └─────┬──────┘ <─────┐
            tool calls │              │ tool results
                       v              │
                 ┌────────────┐ ──────┘
                 │   tools    │  MCP tools (read-only, on Cloud Run)
                 └────────────┘

Why a hand-built graph instead of a one-line prebuilt agent? Every step is
visible and testable: the guardrail runs before any LLM call, the tool budget
is enforced in state (not left to the model), and the trajectory - which tools
were called with which arguments - is recorded for the evals.
"""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from .config import AgentConfig
from .prompts import SYSTEM_PROMPT

MAX_QUESTION_CHARS = 2000


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    tool_calls_made: Annotated[int, operator.add]  # summed across steps
    blocked: bool


def build_llm(cfg: AgentConfig):
    """Gemini on Vertex AI (authenticates with the caller's service account).

    No temperature: Gemini 3.x Flash uses fixed sampling settings and ignores it."""
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(model=cfg.model, vertexai=True, project=cfg.project,
                                  location=cfg.vertex_location, max_retries=2)


def _guardrail(state: AgentState) -> dict:
    """Cheap checks BEFORE spending an LLM call. Deliberately simple: the
    system prompt and the read-only tools are the real protection; this just
    stops empty or oversized inputs early."""
    last = state["messages"][-1]
    text = last.content if isinstance(last.content, str) else str(last.content)
    if not text.strip():
        return {"blocked": True, "messages": [AIMessage("Please ask a question about stores, items, stock or orders.")]}
    if len(text) > MAX_QUESTION_CHARS:
        return {"blocked": True, "messages": [AIMessage(
            f"That message is too long ({len(text)} characters). Please keep questions under {MAX_QUESTION_CHARS}.")]}
    return {"blocked": False}


def build_graph(llm, tools, cfg: AgentConfig):
    llm_with_tools = llm.bind_tools(tools)
    tool_node = ToolNode(tools, handle_tool_errors=True)  # errors go back to the LLM as text

    def agent(state: AgentState) -> dict:
        messages = [SystemMessage(SYSTEM_PROMPT), *state["messages"]]
        if state.get("tool_calls_made", 0) >= cfg.max_tool_calls:
            # Budget spent: force a final answer from what has been gathered.
            messages.append(HumanMessage(
                "Tool budget reached. Answer now using only the tool results above, "
                "and say if anything is missing."))
            final = llm.invoke(messages)
            # Drop any further tool requests so the graph is guaranteed to end.
            return {"messages": [AIMessage(content=final.content)]}
        return {"messages": [llm_with_tools.invoke(messages)]}

    async def tools_step(state: AgentState) -> dict:
        calls = len(state["messages"][-1].tool_calls)
        result = await tool_node.ainvoke(state)
        return {**result, "tool_calls_made": calls}

    graph = StateGraph(AgentState)
    graph.add_node("guardrail", _guardrail)
    graph.add_node("agent", agent)
    graph.add_node("tools", tools_step)
    graph.add_edge(START, "guardrail")
    graph.add_conditional_edges("guardrail", lambda s: END if s.get("blocked") else "agent")
    graph.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")
    return graph.compile()
