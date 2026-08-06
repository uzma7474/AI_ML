from langchain_ollama import ChatOllama

# create an instance of ChatOllama to communicate with ollama models
model = ChatOllama(model="llama3.2:3b")

# send the prompt and get the response
response = model.invoke('what is the color of sky?')

# print the response
print(response.content)