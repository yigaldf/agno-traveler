from agno.agent import Agent
from agno.models.openai import OpenAIChat
import os
from agno.tools.mcp import MCPTools
from mcp import StdioServerParameters
import asyncio
from dotenv import load_dotenv

load_dotenv()

from agno.tools.duckduckgo import DuckDuckGoTools
from agno.tools.newspaper4k import Newspaper4kTools

duckduck_tools = DuckDuckGoTools()

print(f"DuckDuckGoTools: {duckduck_tools.tools}")


agent = Agent(
    name="Research Agent",
    model=OpenAIChat(id="gpt-4o-mini"),
    tools=[
        DuckDuckGoTools(),
        Newspaper4kTools(),
    ],
    markdown=True,
    instructions=[
        "First search the web for relevant articles.",
        "Then read the most relevant pages.",
        "Finally, produce a concise answer with key findings.",
    ],
    # debug_mode = True
)

agent.print_response(
    "What are the latest developments in AI agents?", stream=True
)
