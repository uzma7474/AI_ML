from langchain.tools import tool
from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage
from langchain.agents import create_agent

from rich.console import Console
from rich.markdown import Markdown

from dotenv import load_dotenv
import requests
import os

# create a rich console
console = Console()

# load all env variables from .env file
load_dotenv()

# get the weather api key
WEATHER_API_KEY = os.environ['WEATHER_API_KEY']

@tool
def get_weather(city: str):
    """returns current weather information of a given city"""

    print("---> get_weather is called.")

    # url to get the weather information
    url = f"https://api.openweathermap.org/data/2.5/weather?appid={WEATHER_API_KEY}&units=metric&q={city}"

    # send the request to the API
    response = requests.get(url)

    # return the weather information
    return response.text

@tool
def get_currency_conversion(amount: int):
    """converts USD in INR"""
    print('--> get_currency_conversion')
    return f"{amount * 96}"

@tool
def get_current_time():
    """returns current time of local machine"""
    from datetime import datetime
    return datetime.now().strftime("%Y-%d-%m %H:%M:%S")


# create the model
model = init_chat_model(model="ollama:qwen3.5:0.8b")

# add the tool to the model
tools = [
    get_weather, 
    get_currency_conversion,
    get_current_time
]

# agent
# - autonomouns software which calls the tools if required, connects with model and answers user's query

# create the agent
agent = create_agent(
    # the model to be used as a brain of agent
    model=model,

    # list of tools agent will have an access to
    tools=tools,


    system_prompt="""You are a helpful assistant. 
    You have access to tools 
    - get_weather: used to get the weather information of a city
    - get_currency_conervsion: used to get currency converted
    - get_current_time: used to get the current time of the machine

    Rules:
    - use the tool only when it is required
    - if anwer can be given without a tool, do not use any of the tools
    
    Always answer the question in raw markdown format.
    """
)

# create a tool registry
tool_registry = {
    'get_weather': get_weather,
    'get_currency_conversion': get_currency_conversion
}

while True:
    user_input = input("> ")
    if user_input.lower() in ['exit', 'quit']:
        break

    # send the input and get the response
    response = agent.invoke({
        "messages": [HumanMessage(content=user_input)]
    })

    console.print(Markdown(response['messages'][-1].content))
    print()