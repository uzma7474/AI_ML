from langchain_community.document_loaders import TextLoader, PyMuPDFLoader

def load_text_file(file_name: str):

    # create the loader
    loader = TextLoader(file_path=file_name)

    # load the text data
    data = loader.load()

    print(data)


# load_text_file("./data/sample_data.txt")

def load_pdf_file(file_name: str):

    # create a pdf loader
    loader = PyMuPDFLoader(file_path=file_name)

    # load the contents
    data = loader.load()
    print(data)

# load_pdf_file("./data/sample_data.pdf")