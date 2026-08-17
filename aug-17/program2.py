from langchain.tools import tool
from dotenv import load_dotenv
import requests
import os

# load all env variables from .env file
load_dotenv()

# get the weather api key
WEATHER_API_KEY = os.environ['WEATHER_API_KEY']

# tool
# - function used to get the required data to answer users query
# - must contain
#   - docstring: help about the function

@tool
def get_weather(city):
    """returns weather information of a given city"""

    # url to get the weather information
    url = f"https://api.openweathermap.org/data/2.5/weather?appid={WEATHER_API_KEY}&units=metric&q={city}"

    # send the request to the API
    response = requests.get(url)

    # return the weather information
    return response.json()

# this line will crash the application as tool can not be called
# print(f"temperature in pune = {get_weather('pune')}")

# the following line will invoke the tool with required parameter
print(f"temperature in pune = {get_weather.invoke({'city': 'pune'})}")
