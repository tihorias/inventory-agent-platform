"""Offline tests of the LangGraph agent: a scripted fake LLM drives the graph,
and the REAL MCP server runs as a subprocess over stdio with fake data. This
checks the wiring (graph -> MCP adapters -> server -> tools) without Gemini."""
import asyncio
import uuid

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from inventory_agent.config import AgentConfig
from inventory_agent.mcp_client import load_tools
from inventory_agent.runner import ask


class ScriptedModel(BaseChatModel):
    """Returns pre-written messages in order. bind_tools is a no-op."""

    script: list
    calls: int = 0

    @property
    def _llm_type(self):
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if self.calls >= len(self.script):
            raise AssertionError("LLM called more times than scripted")
        msg = self.script[self.calls]
        self.calls += 1
        return ChatResult(generations=[ChatGeneration(message=msg)])


def call(name, **args):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": uuid.uuid4().hex}])


@pytest.fixture(scope="module")
def tools():
    return asyncio.run(load_tools(AgentConfig(mcp_url="fake")))


def run(question, script, tools, **cfg):
    model = ScriptedModel(script=script)
    result = asyncio.run(ask(question, AgentConfig(mcp_url="fake", **cfg), llm=model, tools=tools))
    return result, model


def test_tools_loaded_over_mcp(tools):
    assert "recommend_reorder" in {t.name for t in tools}


def test_reorder_question_runs_tools_and_records_trajectory(tools):
    result, model = run(
        "Should CA_1 reorder FOODS_3_090?",
        [call("get_platform_status"),
         call("recommend_reorder", store_id="CA_1", item_id="FOODS_3_090"),
         AIMessage("Yes - order it.")],
        tools)
    assert result.answer == "Yes - order it."
    assert result.tools_used == ["get_platform_status", "recommend_reorder"]
    assert not any(t.error for t in result.tool_calls)
    assert "order_units" in result.tool_calls[1].output


def test_tool_errors_are_returned_to_the_model_not_raised(tools):
    result, _ = run("Reorder X?", [call("recommend_reorder", store_id="CA_1", item_id="nope"),
                                   AIMessage("That item id isn't valid.")], tools)
    assert result.tool_calls[0].error
    assert "Invalid item_id" in result.tool_calls[0].output


def test_tool_budget_forces_an_answer(tools):
    # The model would happily keep calling tools; after 2 the graph stops
    # offering them and the (tool-less) final call must produce the answer.
    script = [call("list_stores"), call("list_stores"), AIMessage("Done.")]
    result, model = run("Loop forever", script, tools, max_tool_calls=2)
    assert len(result.tool_calls) == 2
    assert result.answer == "Done."


def test_guardrail_blocks_before_any_llm_call(tools):
    result, model = run("   ", [], tools)
    assert result.blocked and model.calls == 0
