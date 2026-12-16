"""Tool registry: built-in tools plus any MCP tools for the current session."""
from __future__ import annotations

from typing import Any

from langchain_core.tools import BaseTool

from tools.builtin import DataContext, build_builtin_tools


def build_toolset(ctx: DataContext, mcp_tools: list[Any] | None = None) -> list[BaseTool]:
    tools: list[BaseTool] = list(build_builtin_tools(ctx))
    if mcp_tools:
        tools.extend(mcp_tools)
    return tools


def tool_catalogue(tools: list[BaseTool]) -> list[dict]:
    catalogue = []
    for item in tools:
        catalogue.append(
            {
                "name": item.name,
                "description": (item.description or "").strip().split("\n")[0][:240],
                "args": list((item.args or {}).keys()),
            }
        )
    return catalogue
