"""Connect the agent to the MCP server and load its tools as LangChain tools.

Three ways to reach the server, picked by MCP_SERVER_URL:

  https://<service>.run.app/mcp  Cloud Run. The service only accepts callers
                                 with roles/run.invoker, so every request
                                 carries a Google-signed ID token for the
                                 service URL (fetched from the service
                                 account the caller runs as).
  http://localhost:8081/mcp      local server or `make mcp-proxy` (no token).
  fake                           start the server as a subprocess over stdio
                                 with the in-memory fake world (offline tests).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from urllib.parse import urlparse

from langchain_mcp_adapters.client import MultiServerMCPClient

from .config import AgentConfig

REPO_ROOT = Path(__file__).resolve().parents[2]


def _id_token(audience: str) -> str:
    """ID token for calling a private Cloud Run service.

    Works for service accounts (Cloud Run, a VM, or a key file in
    GOOGLE_APPLICATION_CREDENTIALS). A personal gcloud login can't mint these;
    on a laptop use `make mcp-proxy` and http://localhost:8081/mcp instead.
    """
    import google.auth.transport.requests
    import google.oauth2.id_token

    return google.oauth2.id_token.fetch_id_token(google.auth.transport.requests.Request(), audience)


def connection(cfg: AgentConfig) -> dict:
    if cfg.mcp_url == "fake":
        env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(REPO_ROOT / "ml"), str(REPO_ROOT)])}
        return {"transport": "stdio", "command": sys.executable,
                "args": ["-m", "mcp_server.server", "--stdio", "--fake"], "env": env}

    conn = {"transport": "streamable_http", "url": cfg.mcp_url, "timeout": 60}
    parsed = urlparse(cfg.mcp_url)
    if parsed.scheme == "https" and parsed.hostname and parsed.hostname.endswith(".run.app"):
        audience = f"{parsed.scheme}://{parsed.hostname}"  # the service URL, without /mcp
        conn["headers"] = {"Authorization": f"Bearer {_id_token(audience)}"}
    return conn


def client(cfg: AgentConfig) -> MultiServerMCPClient:
    return MultiServerMCPClient({"inventory": connection(cfg)})


async def load_tools(cfg: AgentConfig):
    """The MCP tools as LangChain tools. ID tokens last ~1 hour, so callers that
    run for longer (the dashboard) should call this per conversation."""
    return await client(cfg).get_tools()
