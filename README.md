# CV RAG — FastAPI + Streamlit

Minimal local RAG demo that exposes a FastAPI backend and a Streamlit frontend.

## Requirements

- Python 3.8+
- Create and activate a virtual environment

## Setup

1. Create a venv and install dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate    # Windows
pip install -r requirements.txt
```

2. Create an `.env` in the `app` directory (copy values from the example) and set:

- `PINECONE_API_KEY`
- `OPENROUTER_API_KEY`
- (optional) `PINECONE_HOST`, `PINECONE_CLOUD`, `PINECONE_REGION`

3. Start the backend and frontend:

```bash
# Start FastAPI
.venv\Scripts\python -m uvicorn main:app --host 0.0.0.0 --port 8000

# In another terminal, start Streamlit
.venv\Scripts\python -m streamlit run streamlit_app.py --server.port 8501
```

Open the Streamlit UI at `http://localhost:8501` and use the `Initialize RAG backend` button.

## Notes
- The app auto-creates a Pinecone index named by `PINECONE_INDEX` if it does not exist.
- Large embedding and model downloads may occur on first run (Hugging Face / OpenRouter).

## Project structure

Top-level files in the `app` folder:

```
app/
	Dockerfile           # optional containerization
	main.py              # FastAPI app exposing /ask and /ask-stream
	rag.py               # RAG pipeline: Pinecone retriever + LCEL chain
	streamlit_app.py     # Streamlit frontend UI
	requirements.txt     # Python dependencies
	.env                 # local environment variables (not committed)
	README.md            # this file
	.gitignore           # ignores venv, caches, keys, etc.
```

If you add other modules or assets (CV documents, embeddings, caches), place them
under subfolders and update this README accordingly.
