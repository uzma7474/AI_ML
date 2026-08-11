from langchain_ollama import ChatOllama

# create the model
# temperature: used to control consistency
# - lower value towards 0: the result is more consistent
# - higher value: the result is more creative or inconsistent (used when model has to write articles, stories etc)
model = ChatOllama(model="llama3.2:3b", temperature=0)

# list of messages to be sent to the model
messages = [
    # system prompt
    ('system', 'you are a good assistant, assisting user to answer the question')
]

while True:
    # get user input
    user_input = input("> ")
    if user_input.lower() in ['exit', 'bye', 'quit']:
        break

    # add the user message to the list of messages
    messages.append(('user', user_input))
    
    # send the user input to the llm and get the answer
    response = model.invoke(messages)

    # create the history by adding the llm response to the messages list
    messages.append(('assistant', response.content))

    print(response.content)
    print()
