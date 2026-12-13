"""Agent settings, all from environment variables (12-factor style)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass(frozen=True)
class AgentConfig:
    # Where the MCP tools live:
    #   https://...run.app/mcp   Cloud Run (an ID token is added automatically)
    #   http://localhost:8081/mcp  `make mcp-proxy` or a local server
    #   fake                       start the server over stdio with fake data
    mcp_url: str = field(default_factory=lambda: os.environ.get("MCP_SERVER_URL", "fake"))
    project: str = field(default_factory=lambda: os.environ.get("GCP_PROJECT_ID", ""))
    # Gemini 3.x models on Vertex AI are served from the "global" location.
    vertex_location: str = field(default_factory=lambda: os.environ.get("VERTEX_LOCATION", "global"))
    model: str = field(default_factory=lambda: os.environ.get("GEMINI_MODEL", "gemini-3.8-flash"))
    judge_model: str = field(default_factory=lambda: os.environ.get("JUDGE_MODEL", "gemini-3.8-flash"))
    temperature: float = 0.0          # deterministic-ish answers: easier to evaluate
    max_tool_calls: int = 8           # hard budget per question (cost + loop protection)
    recursion_limit: int = 24         # LangGraph super-step limit, a second safety net
    python: str = field(default_factory=lambda: os.environ.get("AGENT_PYTHON", "python"))
