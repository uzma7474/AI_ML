from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate

# create the model
model = ChatOllama(model="llama3.2:3b", temperature=0)

# embedding function
embedding_function = OllamaEmbeddings(model="nomic-embed-text")

# load the chroma db vector store
db = Chroma(
    # collection name where the embeddings are stored
    collection_name="movies",

    # function used to convert the embedding to text
    embedding_function=embedding_function,

    # directory where the collection is stored
    persist_directory="./chromadb"
)

# define the prompt template
prompt_template = ChatPromptTemplate.from_template("""
You are an intelligent movie assistant.
Do NOT use your knowlege. Strictly use the context provided.
Also provide the citations as well.

Rules:
- do not invent the information
- if the answer is missing, say "I don't know"
- keep the answer concise
- always include the movie name whenever required
- if multiple movies are used, summarize the each one briefly

Context:
{context}

Query:
{query}
""")

while True:
    # get user input
    user_input = input("> ")
    if user_input.lower() in ['exit', 'quit', 'bye']:
        break

    # find similar documents
    documents = db.similarity_search(query=user_input, k=5)

    # build the context
    context = '\n\n'.join([document.page_content for document in documents])

    # create the prompt
    prompt = prompt_template.invoke({
        'query': user_input,
        'context': context
    })

    # send the prompt and get the response
    response = model.invoke(prompt)
    print(response.content)
    print()