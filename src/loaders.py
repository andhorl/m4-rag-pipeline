from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
import whisper

def load_pdf(file_path):
    loader = PyPDFLoader(file_path)
    documents = loader.load()
    return documents

def load_audio(file_path):
    model = whisper.load_model("base")
    res = model.transcribe(file_path)
    return Document(res['text'])