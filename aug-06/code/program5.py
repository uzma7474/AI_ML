from langchain_ollama import ChatOllama

# create the model
model = ChatOllama(model="llama3.2:3b")

while True:

    # get the input from user
    user_input = input("> ")
    if user_input in ['exit', 'quit', 'bye']:
        break

    # send the prompt to the model
    response = model.invoke(user_input)

    # print the response
    print(response.content)
    print()
