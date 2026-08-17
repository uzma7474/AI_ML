from langchain_ollama import ChatOllama

# create the model
model = ChatOllama(model="llama3.2:3b")

while True:
    user_input = input("> ")
    if user_input.lower() in ['exit', 'quit']:
        break

    # send the input and get the response
    response = model.invoke(user_input)
    print(response.content)
    
