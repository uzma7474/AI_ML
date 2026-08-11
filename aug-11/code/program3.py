from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

# get the embedding function
embedding_function = OllamaEmbeddings(model="nomic-embed-text")

# load the chroma db
db = Chroma(
    # collection name where the embeddings are stored
    collection_name="movies",

    # function used to convert the embedding to text
    embedding_function=embedding_function,

    # directory where the collection is stored
    persist_directory="./chromadb"
)

# user query
query = "who is christopher nolan"

# find the similar documents

# includes metadata but does not include the similarity score
# documents = db.similarity_search(query=query, k=5)

# includes the similarity score 
documents = db.similarity_search_with_score(query=query, k=5)

for document in documents:
    print(f"document => {document}")
    print('-' * 80)