import asyncio
import os
import sys
from langchain_core.tools import tool
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

# Calculate path to the server script
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
SERVER_SCRIPT = os.path.join(BASE_DIR, "mcp_server", "server.py")

async def async_search_guidelines(symptom: str) -> str:
    server_params = StdioServerParameters(
        command=sys.executable,
        args=[SERVER_SCRIPT],
    )
    try:
        async with stdio_client(server_params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.call_tool("search_medical_guidelines", arguments={"symptom": symptom})
                return result.content[0].text
    except Exception as e:
        return f"Error communicating with MCP server: {e}"

@tool
def mcp_search_guidelines(symptom: str) -> str:
    """Use this tool to search for medical guidelines based on a symptom via MCP."""
    return asyncio.run(async_search_guidelines(symptom))
