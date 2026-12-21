from pathlib import Path
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from .config import EMBEDDING_MODEL, INDEX_DIR

def get_embeddings():
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
        )
    return embeddings

def build_vectorstore(chunks):
    if not chunks:
        raise ValueError("No chunks provided to build the vectorstore.")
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