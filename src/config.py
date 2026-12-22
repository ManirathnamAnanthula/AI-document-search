from pathlib import Path #
import os
from dotenv import load_dotenv

load_dotenv()

Root = Path(__file__).resolve().parents[1]
DATA_DIR = Root / "data"
INDEX_DIR = Root / ".faiss"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GROQ_MODEL= os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")


CHUNK_SIZE=600
CHUNK_OVERLAP=100
TOP_K=5

