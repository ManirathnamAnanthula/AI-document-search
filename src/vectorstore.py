from pathlib import Path
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from .config import DATA_DIR, EMBEDDING_MODEL, INDEX_DIR
from .ingestion import clean_documents, load_pdfs, split_documents

class NoTextChunksError(ValueError):
    pass

def get_embeddings():
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
        )
    return embeddings

def build_vectorstore(chunks):
    if not chunks:
        raise NoTextChunksError(
            "No text chunks were extracted from the PDFs. "
            "Use text-based PDFs or OCR scanned documents before indexing."
        )
    embeddings = get_embeddings()
    vectorstore = FAISS.from_documents(chunks, embeddings)
   # vectorstore.save_local(INDEX_DIR)
    return vectorstore

def save_vectorstore(store,path=INDEX_DIR):
   Path(path).mkdir(
      parents=True, 
      exist_ok=True
      )

   store.save_local(str(path))

def load_vectorstore(path=INDEX_DIR):
    return FAISS.load_local(str(path), 
                            get_embeddings(),
                            allow_dangerous_deserialization=True)

def load_or_build_vectorstore(data_dir=DATA_DIR, path=INDEX_DIR):
    index_path = Path(path)
    if (
        (index_path / "index.faiss").is_file()
        and (index_path / "index.pkl").is_file()
    ):
        return load_vectorstore(index_path)

    documents = clean_documents(load_pdfs(Path(data_dir).glob("*.pdf")))
    chunks = split_documents(documents)
    return build_vectorstore(chunks)