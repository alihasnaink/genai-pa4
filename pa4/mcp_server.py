"""The tools as an MCP server, and the client-side conversions (A2). YOURS, except the __main__ block.

MCP (Model Context Protocol) is how agents discover and call tools that live in another process. Here the
server wraps the same functions as tools.py, and mcp_bridge.MCPToolBox connects your agent to it:

    server = build_mcp_server(task_dir)          # yours
    tools = MCPToolBox(server)                   # provided; uses mcp_tools_to_openai + call_result_to_text
    run_agent(task_dir, llm_fn, tools=tools)     # the agent cannot tell the difference

`python -m pa4.mcp_server TASK_DIR` serves one task over stdio, so any MCP client can use your tools. (The Section B
team calls the tools in-process and does not need MCP.)
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

from mcp import types
from mcp.server.fastmcp import FastMCP

from . import tools as T


def build_mcp_server(task_dir) -> FastMCP:
    """Return a FastMCP server named "pa4-tools" exposing the six tools of tools.py for task_dir.

    Each MCP tool has the same name, the same parameter names, types and defaults (minus task_dir) and the
    same description as its entry in tools.TOOL_SPECS, and calls the tools.py function. A ToolError must
    reach the client as an MCP tool error (CallToolResult.isError is True), not as a normal result.
    """
    task_dir = Path(task_dir)
    descriptions = {s["function"]["name"]: s["function"]["description"] for s in T.TOOL_SPECS}
    server = FastMCP("pa4-tools")

    @server.tool(description=descriptions["list_files"])
    def list_files() -> str:
        return T.list_files(task_dir)

    @server.tool(description=descriptions["view_file"])
    def view_file(path: str, start: int = 1, window: int = T.VIEW_DEFAULT) -> str:
        return T.view_file(task_dir, path, start, window)

    @server.tool(description=descriptions["search_code"])
    def search_code(pattern: str, max_hits: int = 30) -> str:
        return T.search_code(task_dir, pattern, max_hits)

    @server.tool(description=descriptions["edit_file"])
    def edit_file(path: str, old_str: str, new_str: str) -> str:
        return T.edit_file(task_dir, path, old_str, new_str)

    @server.tool(description=descriptions["edit_lines"])
    def edit_lines(path: str, start: int, end: int, new_text: str) -> str:
        return T.edit_lines(task_dir, path, start, end, new_text)

    @server.tool(description=descriptions["run_tests"])
    def run_tests() -> str:
        return T.run_tests(task_dir)

    return server


def mcp_tools_to_openai(mcp_tools: list[types.Tool]) -> list[dict]:
    """Convert the result of an MCP tools/list into OpenAI function specs.

    One spec per tool, in order: {"type": "function", "function": {"name": tool.name, "description":
    tool.description or "", "parameters": tool.inputSchema}}. Copy the schema; do not mutate the input.
    """
    return [{"type": "function", "function": {"name": tool.name, "description": tool.description or "",
                                              "parameters": copy.deepcopy(tool.inputSchema)}}
            for tool in mcp_tools]


def call_result_to_text(result: types.CallToolResult) -> str:
    """Turn an MCP CallToolResult into the string the model sees.

    Join the .text of every TextContent item with "\\n"; any other content item becomes
    f"[{item.type} content omitted]". If result.isError is true, prefix the whole thing with "ERROR: " so the
    agent loop treats it like any other tool error.
    """
    parts = [item.text if isinstance(item, types.TextContent) else f"[{item.type} content omitted]"
             for item in result.content or []]
    text = "\n".join(parts)
    return "ERROR: " + text if result.isError else text


if __name__ == "__main__":  # PROVIDED: serve one task over stdio, for any MCP client
    build_mcp_server(sys.argv[1]).run()
