# import the ChatOpenAI class from langchain
from langchain_openai import ChatOpenAI

from dotenv import load_dotenv

# load all the environment variables from .env file
load_dotenv()

# create an instance of OpenAI
client = ChatOpenAI(model="gpt-4")

# send the prompt and get the response
# behind the scene the langchain invokes the provider specific APIs
response = client.invoke('what is the color of sky?')

# print the response
print(response.content)