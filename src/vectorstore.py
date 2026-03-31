import os
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
import loaders

def load_vectorstore(embeddings):
    if not(os.path.exists("././chroma_db")):
        return create_vectorstore(embeddings)
    else :
        return Chroma(embedding_function=embeddings, collection_name="vectorstore", persist_directory="././chroma_db")

def create_vectorstore(embeddings):
    resourcesdir = "./resources"
    docs = []
    for f in os.listdir(resourcesdir):
        if("pdf" in f):
            docs.extend(loaders.load_pdf(os.path.join(resourcesdir, f)))
        else:
            docs.append(loaders.load_audio(os.path.join(resourcesdir, f)))
    chunks = split_documents(docs)
    return Chroma.from_documents(chunks, embeddings, collection_name="vectorstore", persist_directory="././chroma_db")

def split_documents(documents):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150
    )
    return text_splitter.split_documents(documents)