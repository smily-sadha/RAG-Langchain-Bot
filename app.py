import os
import requests
from typing import Dict

from dotenv import load_dotenv
from flask import Flask, render_template, request, jsonify

from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_core.runnables.history import RunnableWithMessageHistory

from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

# -----------------------------
# Config
# -----------------------------
SIMILARITY_THRESHOLD = 0.55
TOP_K = 4

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY missing in .env")

GEMINI_URL = f"https://generativelanguage.googleapis.com/v1/models/gemini-2.5-flash:generateContent?key={API_KEY}"

app = Flask(__name__)

# -----------------------------
# Embeddings + Vectorstore
# -----------------------------
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = FAISS.load_local("index", embeddings)

# -----------------------------
# Gemini Wrapper
# -----------------------------
def call_gemini(prompt: str) -> str:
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

# -----------------------------
# Retrieval
# -----------------------------
def retrieve_context(inputs: Dict) -> Dict:
    question = inputs["question"]

    results = vectorstore.similarity_search_with_score(question, k=TOP_K)

    filtered_chunks = []

    for doc, score in results:
        similarity = 1 / (1 + score)

        if similarity >= SIMILARITY_THRESHOLD:
            filtered_chunks.append(doc.page_content)

    context = "\n\n".join(filtered_chunks) if filtered_chunks else ""

    return {
        **inputs,
        "context": context
    }

# -----------------------------
# Prompt Builder
# -----------------------------
prompt_template = PromptTemplate.from_template(
"""
You are a hospital policy compliance assistant.

MANDATORY RULES:

- Answer ONLY using the provided context
- Use conversation history when relevant
- Do NOT use external knowledge
- Do NOT infer or assume
- If answer not explicitly present → reply EXACTLY:

Not found in hospital policy.

Conversation History:
{history}

Context:
{context}

Question:
{question}
"""
)

def build_prompt(inputs: Dict) -> str:
    return prompt_template.format(**inputs)

# -----------------------------
# LangChain Pipeline
# -----------------------------
chain = (
    RunnableLambda(retrieve_context)
    | RunnableLambda(build_prompt)
    | RunnableLambda(call_gemini)
)

# -----------------------------
# Memory Store
# -----------------------------
store: Dict[str, ChatMessageHistory] = {}

def get_session_history(session_id: str) -> ChatMessageHistory:
    if session_id not in store:
        store[session_id] = ChatMessageHistory()
    return store[session_id]

chain_with_memory = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="question",
    history_messages_key="history"
)

# -----------------------------
# Routes
# -----------------------------
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/ask", methods=["POST"])
def ask():
    user_message = request.json.get("message")
    session_id = request.json.get("session_id", "default")

    answer = chain_with_memory.invoke(
        {"question": user_message},
        config={"configurable": {"session_id": session_id}}
    )

    if not answer.strip():
        answer = "Not found in hospital policy."

    return jsonify({"answer": answer})

# -----------------------------
# Run
# -----------------------------
if __name__ == "__main__":
    app.run(debug=True)
