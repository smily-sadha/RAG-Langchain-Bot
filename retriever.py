from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = FAISS.load_local(
    "index",
    embeddings
)


retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

query = "Who is allowed to collect lab reports?"

docs = retriever.get_relevant_documents(query)

print("\nTop Retrieved Chunks:\n")

for i, doc in enumerate(docs, 1):
    print(f"\n--- Chunk {i} ---")
    print(doc.page_content[:500])
