from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

llm=groq_chat = ChatGroq(
    model="openai/gpt-oss-20b"
)
response=llm.invoke("what is the of India?")

print(response.content)