from langchain_ollama import ChatOllama
import requests

# create the model interface
model = ChatOllama(model="llama3.2:3b")

def get_current_weather(city: str):
    api_key = "6ec7078f89fc4f5467c36bce730684c3"

    # url to get the current weather data
    url = f"https://api.openweathermap.org/data/2.5/weather?appid={api_key}&units=metric&q={city}"

    # send the GET request and get the weather data
    response = requests.get(url)

    # check the response
    if response.status_code == 200:

        # print the output
        # print(response.text)

        return response.text

# get city input from user
city = input("enter city: ")

# get the weather from city
weather_data = get_current_weather(city="pune")

# create the prompt
prompt = f"""
You are a weather expert helping user to understand the current weather in {city}.

Find the weather data below:
{weather_data}

Explain the weather scenario to the user.
"""

# Summarize the weather information in one line.

# send the prompt to the model
response = model.invoke(prompt)
print(response.content)