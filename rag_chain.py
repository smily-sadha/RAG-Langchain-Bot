import os
import requests
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

SIMILARITY_THRESHOLD = 0.55
TOP_K = 4

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY missing in .env")

GEMINI_URL = f"https://generativelanguage.googleapis.com/v1/models/gemini-2.5-flash:generateContent?key={API_KEY}"

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = FAISS.load_local("index", embeddings)

def call_gemini(prompt: str):
    payload = {
        "contents": [
            {
                "parts": [{"text": prompt}]
            }
        ]
    }

    response = requests.post(GEMINI_URL, json=payload)

    if response.status_code != 200:
        return "Model API error."

    data = response.json()
    return data["candidates"][0]["content"]["parts"][0]["text"]

def retrieve_with_threshold(query: str):
    results = vectorstore.similarity_search_with_score(query, k=TOP_K)

    filtered_docs = []

    for doc, score in results:
        similarity = 1 / (1 + score)

        if similarity >= SIMILARITY_THRESHOLD:
            filtered_docs.append(doc)

    return filtered_docs

def ask_rag(question: str):
    docs = retrieve_with_threshold(question)

    if not docs:
        print("\nAnswer:")
        print("Not found in hospital policy.")
        return

    context = "\n\n".join([doc.page_content for doc in docs])

    prompt = f"""
You are a hospital policy compliance assistant.

MANDATORY RULES:

- Answer ONLY using the provided context
- Do NOT use external knowledge
- Do NOT infer or assume
- If answer not explicitly present → reply EXACTLY:

Not found in hospital policy.

Context:
{context}

Question:
{question}
"""

    answer = call_gemini(prompt)

    print("\nAnswer:")
    print(answer)

if __name__ == "__main__":
    while True:
        q = input("\nAsk question (or type exit): ")

        if q.lower() == "exit":
            break

        ask_rag(q)
