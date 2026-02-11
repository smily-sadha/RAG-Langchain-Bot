from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = FAISS.load_local("index", embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

queries = [
    "Who is responsible for admitting patients?",
    "ICU admission criteria"
]

for q in queries:
    print("\n====================")
    print("QUERY:", q)

    docs = retriever.get_relevant_documents(q)

    for i, doc in enumerate(docs, 1):
        print(f"\n--- Chunk {i} ---")
        print("SOURCE:", doc.metadata.get("source"))
        print(doc.page_content[:400])
