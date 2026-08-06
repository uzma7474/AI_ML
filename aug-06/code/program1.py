from dotenv import load_dotenv
from openai import OpenAI

# load all the keys from .env file
load_dotenv()

# create an instane of OpenAI (client) to communicate with required model
client = OpenAI()

# send the prompt along with the model name to the client
response = client.responses.create(
    model="gpt-5-nano",
    input="what is the color of sky?"
)

# print the response
print(response.output_text)
