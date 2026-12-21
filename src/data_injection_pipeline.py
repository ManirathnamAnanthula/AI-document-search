from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import (RecursiveCharacterTextSplitter)
from .config import CHUNK_SIZE, CHUNK_OVERLAP


def load_pdf(file_path):

    docs = []

    for path in file_path:
        path = Path(path)
        loader = PyPDFLoader(str(path)).load()
        #docs.extend(loader.load())

        for d in loader:
            d.metadata["source"] = path.name
            d.metadata['page'] =(
                int(d.metadata.get('page', 0)) + 1
            )
        docs.extend(loader)
    return docs

def clean_documents(documents):

    for doc in documents:
        doc.page_content= " ".join(doc.page_content.split())
        
    return [doc for doc in documents if doc.page_content.strip() ]

def split_documents(documents, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", "",". ","."]
    )
    chunks = splitter.split_documents(documents)

    for i,c in enumerate(chunks):
        c.metadata["chunk_id"] = i 
    return chunks
