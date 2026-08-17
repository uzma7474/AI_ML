from dotenv import load_dotenv
import requests
import os
from fastmcp import FastMCP

# load all env variables from .env file
load_dotenv()

# create a mcp server
mcp = FastMCP(name="my dummy mcp server")

# get the weather api key
WEATHER_API_KEY = os.environ['WEATHER_API_KEY']

@mcp.tool()
def get_weather(city: str):
    """returns current weather information of a given city"""

    print("---> get_weather is called.")

    # url to get the weather information
    url = f"https://api.openweathermap.org/data/2.5/weather?appid={WEATHER_API_KEY}&units=metric&q={city}"

    # send the request to the API
    response = requests.get(url)

    # return the weather information
    return response.text

@mcp.tool()
def get_currency_conversion(amount: int):
    """converts USD in INR"""
    print('--> get_currency_conversion')
    return f"{amount * 96}"

@mcp.tool()
def get_current_time():
    """returns current time of local machine"""
    from datetime import datetime
    return datetime.now().strftime("%Y-%d-%m %H:%M:%S")

# run the mcp server
mcp.run()