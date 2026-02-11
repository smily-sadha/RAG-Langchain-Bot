# RAG LangChain (Hospital Policy Compliance Assistant)

A small Retrieval-Augmented Generation (RAG) project for answering **hospital policy** questions using:

- **FAISS** for local vector search (stored in `index/`)
- **HuggingFace sentence-transformers** embeddings (`all-MiniLM-L6-v2`)
- **Gemini** (`gemini-2.5-flash`) for generation
- A simple **Flask** UI (`app.py` + `templates/`)

The assistant is instructed to answer **only** from retrieved context. If the answer isn’t explicitly in the retrieved policy text, it responds:

> `Not found in hospital policy.`

## Project layout

- `data/raw/`: put your source PDFs here
- `ingest.py`: reads PDFs → chunks text → builds FAISS index in `index/`
- `index/`: persisted FAISS vectorstore (created by `ingest.py`)
- `app.py`: Flask app + RAG chain + conversation memory
- `rag_chain.py`: CLI loop for asking questions in the terminal
- `retriever.py`: quick script to print top retrieved chunks for a query
- `verify_context.py`: prints retrieved chunks for a couple of sample queries
- `templates/`: Flask HTML templates (UI)

## Requirements

- Python 3.10+ recommended
- A Gemini API key (set as `GEMINI_API_KEY`)

## Setup (Windows / PowerShell)

Create and activate a virtual environment:

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=YOUR_KEY_HERE
```

## Add your PDFs

Place policy PDFs in:

- `data/raw/`

Example:

- `data/raw/hospital_policy.pdf`

## Build the index (ingest)

Run:

```bash
python ingest.py
```

This will:

- Load pages from all PDFs in `data/raw/`
- Split into chunks (`chunk_size=800`, `chunk_overlap=150`)
- Build and save a FAISS index to `index/`

## Run the web app

Start Flask:

```bash
python app.py
```

Then open the app at the URL shown in your terminal (Flask default is typically `http://127.0.0.1:5000`).

## Run the CLI version

Ask questions in the terminal:

```bash
python rag_chain.py
```

Type `exit` to quit.

## How retrieval works (important)

In `app.py` and `rag_chain.py`, retrieval uses:

- `TOP_K = 4`
- `SIMILARITY_THRESHOLD = 0.55`

It calls FAISS `similarity_search_with_score()`, converts distance to a pseudo-similarity:

\[
similarity = \frac{1}{1 + score}
\]

Only chunks meeting the threshold are included as context.

## Troubleshooting

- **`GEMINI_API_KEY missing in .env`**
  - Ensure you created `.env` in the repo root and it contains `GEMINI_API_KEY=...`.

- **`FAISS.load_local("index", ...)` fails**
  - You probably haven’t built the index yet. Run `python ingest.py` to create `index/`.

- **Answers are often `Not found in hospital policy.`**
  - Your PDFs may not contain the answer text.
  - Retrieval may be too strict; consider lowering `SIMILARITY_THRESHOLD` or increasing `TOP_K` in `app.py` (and `rag_chain.py` if using CLI).

- **PDF text seems empty**
  - Some PDFs are scanned images. `pypdf` won’t OCR; you’d need OCR preprocessing before ingestion.

## Notes

- Don’t commit secrets. Keep `.env` local.
- If you’re committing this repo, it’s typical to exclude virtual environments and generated indices (`.venv/`, `venv/`, `index/`) via `.gitignore`.

