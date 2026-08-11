from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

# create the model
# model = ChatOllama(model="qwen3.5:0.8b")
model = ChatOpenAI(model="gpt-4")

# create a prompt template
# - this template has a variable named query which will be replaced with user's query later
prompt_template = ChatPromptTemplate.from_template("""
You are integration engineer and share details of whether request is success or failed - this is for Business user dont add technical details check if it is success or failed. 
Use trace id to trace request and find similar request.
Do NOT use your knowlege. Strictly use the context provided.

Rules:
- do not invent the information
- if the answer is missing, say "I don't know"
- keep the answer concise

Context:
{context}

Query:
{query}
""")

# read the files to build the context
with open("./logs.txt", "r") as file:
    context = file.read()

while True:
    # get user input
    user_input = input("> ")
    if user_input.lower() in ['exit', 'bye', 'quit']:
        break

    # get the prompt by replacing the template variable with user's query
    prompt = prompt_template.invoke({
        'query': user_input,
        'context': context
    })
    
    # send the user input to the llm and get the answer
    response = model.invoke(prompt)

    print(response.content)
    print()
