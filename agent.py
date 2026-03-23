import asyncio
import logging

from agents import Agent, RunHooks, RunContextWrapper, Runner
from agents.mcp import MCPServerStreamableHttp, MCPServerStreamableHttpParams, create_static_tool_filter
from agents.tool import Tool

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")

# Tools the agent is permitted to use.
# update_task and delete_task are intentionally excluded.
ALLOWED_TOOLS = ["create_task", "list_tasks", "get_task", "search_tasks"]

MAX_OUTPUT_LENGTH = 1000


class ToolLoggingHooks(RunHooks):
    """Logs each tool call and truncates the output before it reaches the agent."""

    async def on_tool_start(
        self,
        context: RunContextWrapper,
        agent: Agent,
        tool: Tool,
    ) -> None:
        logger.info("tool call: %s", tool.name)

    async def on_tool_end(
        self,
        context: RunContextWrapper,
        agent: Agent,
        tool: Tool,
        result: str,
    ) -> None:
        if len(result) > MAX_OUTPUT_LENGTH:
            logger.info(
                "tool output from '%s' truncated (%d -> %d chars)",
                tool.name,
                len(result),
                MAX_OUTPUT_LENGTH,
            )


def build_mcp_server() -> MCPServerStreamableHttp:
    return MCPServerStreamableHttp(
        params=MCPServerStreamableHttpParams(url="http://localhost:8001/mcp"),
        name="task-manager",
        tool_filter=create_static_tool_filter(allowed_tool_names=ALLOWED_TOOLS),
        cache_tools_list=True,
    )


def build_agent(mcp_server: MCPServerStreamableHttp) -> Agent:
    return Agent(
        name="Task Assistant",
        instructions=(
            "You are a task management assistant. "
            "You can create, list, retrieve, and search tasks. "
            "You cannot update or delete tasks; tell the user if they ask for that. "
            "Always reply in Swedish."
        ),
        mcp_servers=[mcp_server],
    )


async def main() -> None:
    mcp_server = build_mcp_server()
    agent = build_agent(mcp_server)
    hooks = ToolLoggingHooks()

    print("Task Manager Agent. Skriv 'avsluta' for att stanga.\n")

    async with mcp_server:
        while True:
            user_input = input("Du: ").strip()
            if not user_input:
                continue
            if user_input.lower() in {"avsluta", "exit", "quit"}:
                break

            result = await Runner.run(agent, input=user_input, hooks=hooks)
            print(f"\nAgent: {result.final_output}\n")


if __name__ == "__main__":
    asyncio.run(main())