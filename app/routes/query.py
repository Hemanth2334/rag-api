from fastapi import APIRouter
from pydantic import BaseModel
from groq import Groq
from dotenv import load_dotenv
import os
import json
import numpy as np
from app.database import get_conn
from app.embeddings import get_embedding

load_dotenv()
router = APIRouter()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

def cosine_similarity(a, b):
    a, b = np.array(a), np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

class QueryRequest(BaseModel):
    question: str
    chat_history: list = []
    top_k: int = 5

@router.post("/query")
async def query_documents(req: QueryRequest):
    q_embedding = get_embedding(req.question)

    conn = get_conn()
    cur = conn.cursor()
    cur.execute("SELECT content, filename, chunk_index, embedding FROM documents")
    rows = cur.fetchall()
    cur.close()
    conn.close()

    scored = []
    for row in rows:
        emb = json.loads(row[3])
        score = cosine_similarity(q_embedding, emb)
        scored.append((score, row[0], row[1], row[2]))

    scored.sort(reverse=True)
    top = scored[:req.top_k]

    context = "\n\n".join([
        f"[Source: {r[2]}, chunk {r[3]}]\n{r[1]}"
        for r in top
    ])
    sources = [{"filename": r[2], "chunk": r[3], "score": float(r[0])} for r in top]

    messages = [
        {"role": "system", "content": f"""You are a helpful assistant that answers questions based on provided documents.
Always cite your sources using [Source: filename] references.
Only use information from the context below.

CONTEXT:
{context}"""}
    ] + req.chat_history + [
        {"role": "user", "content": req.question}
    ]

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=messages
    )
    answer = response.choices[0].message.content

    return {
        "answer": answer,
        "sources": sources,
        "chat_history": req.chat_history + [
            {"role": "user", "content": req.question},
            {"role": "assistant", "content": answer}
        ]
    }