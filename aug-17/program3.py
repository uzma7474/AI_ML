from langchain.tools import tool
# from langchain_ollama import ChatOllama
from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

from dotenv import load_dotenv
import requests
import os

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
    return amount * 96

# create the model
model = init_chat_model(model="ollama:llama3.2:3b")

# add the tool to the model
model = model.bind_tools([get_weather, get_currency_conversion])

# create the list of messages
messages = [
    SystemMessage(content="""You are a helpful assistant. Answer users query.""")
]

while True:
    user_input = input("> ")
    if user_input.lower() in ['exit', 'quit']:
        break

    # add the user prompt to the messages
    messages.append(HumanMessage(content=user_input))

    # send the input and get the response
    response = model.invoke(messages)

    # check if the tool call is required
    if response.tool_calls:

        # get the tool information
        for tool in response.tool_calls:

            print(f"calling tool {tool['name']}")

            if tool['name'] == 'get_weather':

                # call the tool and get the result
                result = get_weather.invoke(tool['args'])
                print(f"result = {result}")

                # add this result to the messages
                messages.append(AIMessage(content=result))

                # get the final answer from model
                final_response = model.invoke(messages)
                print(final_response)

    else:
        print(f"there is not need to call any tool")
        print(response.content)
