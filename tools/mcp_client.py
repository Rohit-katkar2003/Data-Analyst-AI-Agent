"""MCP client manager.

Spawns the local data server over stdio, keeps one session open for the whole
analysis run, and converts its tools into LangChain tools.
"""
from __future__ import annotations

import json
import logging
import os
import sys
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator

from core.config import BASE_DIR, settings

logger = logging.getLogger(__name__)


@dataclass
class MCPToolInfo:
    name: str
    description: str
    server: str
    input_schema: dict = field(default_factory=dict)


@dataclass
class MCPToolkit:
    tools: list[Any] = field(default_factory=list)
    infos: list[MCPToolInfo] = field(default_factory=list)
    connected: bool = False
    error: str | None = None
    session: Any = None

    def public_infos(self) -> list[dict]:
        return [
            {
                "name": info.name,
                "description": info.description,
                "server": info.server,
                "input_schema": info.input_schema,
            }
            for info in self.infos
        ]


def _load_config() -> dict:
    path = BASE_DIR / settings.MCP_CONFIG_PATH
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Could not read %s: %s", path, exc)
    return {
        "servers": {
            "data": {
                "command": "${PYTHON}",
                "args": ["${PROJECT_ROOT}/mcp_servers/data_server.py"],
                "transport": "stdio",
                "env": {"PYTHONPATH": "${PROJECT_ROOT}"},
            }
        }
    }


def _substitute(value: str) -> str:
    return (
        value.replace("${PYTHON}", sys.executable)
        .replace("${PROJECT_ROOT}", str(BASE_DIR))
        .replace("${CWD}", os.getcwd())
    )


def _server_params() -> tuple[str, dict]:
    config = _load_config()
    servers = config.get("servers") or {}
    if "data" not in servers:
        raise RuntimeError("No 'data' server configured in mcp_config.json")
    server = servers["data"]
    command = _substitute(str(server.get("command", sys.executable)))
    args = [_substitute(str(a)) for a in server.get("args", [])]
    env = dict(os.environ)
    for key, value in (server.get("env") or {}).items():
        env[str(key)] = _substitute(str(value))
    env.setdefault("PYTHONUNBUFFERED", "1")
    return command, {"args": args, "env": env, "transport": server.get("transport", "stdio")}


@asynccontextmanager
async def open_mcp_toolkit(dataset_path: str | None = None) -> AsyncIterator[MCPToolkit]:
    """Open a stdio MCP session and yield LangChain tools bound to it."""
    if not settings.MCP_ENABLED:
        yield MCPToolkit(connected=False, error="MCP disabled")
        return

    try:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
        from langchain_mcp_adapters.tools import load_mcp_tools
    except Exception as exc:  # pragma: no cover - optional dependency
        logger.warning("MCP SDK unavailable: %s", exc)
        yield MCPToolkit(connected=False, error=f"MCP SDK unavailable: {exc}")
        return

    try:
        command, options = _server_params()
    except Exception as exc:
        yield MCPToolkit(connected=False, error=str(exc))
        return

    params = StdioServerParameters(
        command=command,
        args=options["args"],
        env=options["env"],
    )

    try:
        async with stdio_client(params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()

                if dataset_path:
                    result = await session.call_tool("load_dataset", {"path": str(dataset_path)})
                    text = _content_text(result)
                    logger.info("MCP dataset load: %s", text)

                listed = await session.list_tools()
                infos = [
                    MCPToolInfo(
                        name=tool.name,
                        description=tool.description or "",
                        server="data",
                        input_schema=getattr(tool, "inputSchema", {}) or {},
                    )
                    for tool in listed.tools
                ]

                tools = await load_mcp_tools(
                    session,
                    server_name="data",
                    tool_name_prefix=True,
                    handle_tool_errors=True,
                )
                # The dataset is loaded by the manager, not by the model.
                tools = [t for t in tools if not t.name.endswith("load_dataset")]

                yield MCPToolkit(
                    tools=tools,
                    infos=[i for i in infos if not i.name.endswith("load_dataset")],
                    connected=True,
                    session=session,
                )
    except Exception as exc:  # pragma: no cover - server may not be installed
        logger.warning("MCP session failed: %s", exc)
        yield MCPToolkit(connected=False, error=str(exc))


def _content_text(result: Any) -> str:
    parts = []
    for item in getattr(result, "content", []) or []:
        text = getattr(item, "text", None)
        if text:
            parts.append(text)
    return "\n".join(parts) or str(result)


async def list_mcp_tools() -> dict:
    """Return the MCP tool catalogue (used by the API/UI)."""
    async with open_mcp_toolkit(None) as toolkit:
        return {
            "connected": toolkit.connected,
            "error": toolkit.error,
            "tools": toolkit.public_infos(),
        }
