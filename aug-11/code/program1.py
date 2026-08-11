from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate

# create the model
model = ChatOllama(model="llama3.2:3b")

# create a prompt template
# - this template has a variable named query which will be replaced with user's query later
prompt_template = ChatPromptTemplate.from_template("""
You are a good assistant answering user's query.
Strictly do not use your own knowledge.
Use the context provided in the prompt strictly.

Query:
{query}
""")

while True:
    # get user input
    user_input = input("> ")
    if user_input.lower() in ['exit', 'bye', 'quit']:
        break

    # get the prompt by replacing the template variable with user's query
    prompt = prompt_template.invoke({
        'query': user_input
    })
    
    # send the user input to the llm and get the answer
    response = model.invoke(prompt)

    print(response.content)
    print()
