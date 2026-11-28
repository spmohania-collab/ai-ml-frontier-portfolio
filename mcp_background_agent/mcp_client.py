from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


SERVER_SCRIPT = Path(__file__).resolve().parent / "mcp_server.py"


async def _discover_tools_async() -> dict[str, Any]:
    params = StdioServerParameters(command=sys.executable, args=[str(SERVER_SCRIPT)])
    async with stdio_client(params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            result = await session.list_tools()
            tools_list = []
            for t in result.tools:
                schema = getattr(t, "input_schema", None) or getattr(t, "inputSchema", {})
                tools_list.append(
                    {
                        "name": t.name,
                        "description": t.description or "",
                        "inputSchema": schema,
                    }
                )
            rpc_request = {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
            rpc_response = {"jsonrpc": "2.0", "id": 1, "result": {"tools": tools_list}}
            return {
                "tools": tools_list,
                "rpc_request": rpc_request,
                "rpc_response": rpc_response,
            }


async def _call_tool_async(tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    params = StdioServerParameters(command=sys.executable, args=[str(SERVER_SCRIPT)])
    async with stdio_client(params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            result = await session.call_tool(tool_name, arguments)
            texts = [getattr(c, "text", str(c)) for c in result.content]
            raw_text = "\n".join(texts)
            try:
                parsed_output = json.loads(raw_text)
            except Exception:
                parsed_output = raw_text

            rpc_request = {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": tool_name, "arguments": arguments},
            }
            rpc_response = {
                "jsonrpc": "2.0",
                "id": 2,
                "result": {"content": [{"type": "text", "text": parsed_output}], "isError": bool(getattr(result, "isError", False))},
            }
            return {
                "raw_text": raw_text,
                "parsed": parsed_output,
                "rpc_request": rpc_request,
                "rpc_response": rpc_response,
            }


def discover_mcp_tools() -> dict[str, Any]:
    return asyncio.run(_discover_tools_async())


def invoke_mcp_tool(tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return asyncio.run(_call_tool_async(tool_name, arguments))
