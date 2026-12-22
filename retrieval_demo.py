from src.vectorstore import load_or_build_vectorstore, get_embeddings

question="what is the minimum attendence requirement"

print (question)

embeddings = get_embeddings()

querty_vector = embeddings.embed_query(question)

#perform a similarity search in the vectorstore
vectorstore = load_or_build_vectorstore()
results = vectorstore.similarity_search(question, k=5)
print("Top 1 results:",(results[0].page_content))
print("\n Top 2 results:",(results[1].page_content))
print("\n Top 3 results:",(results[2].page_content))
print("\n Top 4 results:",(results[3].page_content))