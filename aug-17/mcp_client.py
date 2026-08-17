from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage
from langchain.agents import create_agent
from langchain_mcp_adapters.client import MultiServerMCPClient

from rich.console import Console
from rich.markdown import Markdown

import asyncio

# create a rich console
console = Console()

async def main():
        
    # create the model
    model = init_chat_model(model="ollama:qwen3.5:0.8b")

    # create mcp configuration
    config = {
        "mcp_demo": {
            "transport": "stdio",
            "command": "/Users/amitk/.pyenv/shims/python",
            "args": ["mcp_server.py"]
        }
    }

    # create a client
    client = MultiServerMCPClient(config)

    # get the list of tools from mcp server
    tools = await client.get_tools()
    print(tools)

    # create the agent
    agent = create_agent(
        # the model to be used as a brain of agent
        model=model,

        # list of tools agent will have an access to
        tools=tools,

        system_prompt="""You are a helpful assistant. 
        Always answer the question in raw markdown format.
        """
    )

    while True:
        user_input = input("> ")
        if user_input.lower() in ['exit', 'quit']:
            break

        # send the input and get the response
        response = await agent.ainvoke({
            "messages": [HumanMessage(content=user_input)]
        })

        console.print(Markdown(response['messages'][-1].content))
        print()

asyncio.run(main())