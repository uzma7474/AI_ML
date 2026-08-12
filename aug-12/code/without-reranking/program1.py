from flask import Flask, jsonify, request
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
    persist_directory="../chromadb"
)

# get the retriever
retriever = db.as_retriever(
    # maximum marginal relevance
    search_type="mmr", 
    search_kwargs={
        # return 5 top relevent documents
        "k": 5, 

        # fetch top 10 and then send only top 5 relevent from them
        "fetch_k": 10
    }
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

# create a flask app (REST server)
app = Flask(__name__)

# health API
@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        "status": "success"
    })

# answer query API
@app.route('/query', methods=['POST'])
def query():
    # get the json body
    payload = request.get_json()
    if payload is None:
        return jsonify({
            "status": "error",
            "error": "payload is mandatory"
        })

    # get the query from the payload
    query = payload.get('query')
    if query is None:
        return jsonify({
            "status": "error",
            "error": "query is mandatory"
        })

    # find similar documents
    documents = retriever.invoke(input=query)

    # grab the contents from the documents
    document_contents = [
        {
            "content": document.page_content, 
            "metadata": document.metadata
        } for document in documents]

    # build the context
    context = '\n\n'.join([document.page_content for document in documents])

    # create the prompt
    prompt = prompt_template.invoke({
        'query': query,
        'context': context
    })

    # send the prompt and get the response
    response = model.invoke(prompt)

    return jsonify({
        "status": "success",
        "result": response.content,
        "documents": document_contents
    })

# run the server
app.run(host="0.0.0.0", port=5200, debug=True)