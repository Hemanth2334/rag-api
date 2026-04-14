# RAG Q&A API

A production-style Retrieval-Augmented Generation (RAG) system built from scratch.

## Tech Stack
- **FastAPI** — REST API framework
- **PostgreSQL** — Document and embedding storage
- **Sentence Transformers** — Local embeddings (all-MiniLM-L6-v2)
- **Groq (Llama 3.3 70B)** — LLM for answer generation
- **NumPy** — Cosine similarity search

## Features
- Upload PDF documents via REST API
- Vector similarity search across 100+ documents
- Cited answers with source references
- Chat history support
- Modular route structure

## API Endpoints
- `POST /upload` — Upload a PDF document
- `POST /query` — Ask a question and get a cited answer
- `GET /` — Health check

## Setup
1. Clone the repo
2. Install dependencies: `pip install -r requirements.txt`
3. Set up `.env` with `DATABASE_URL` and `GROQ_API_KEY`
4. Run: `uvicorn app.main:app --reload`
