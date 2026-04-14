from fastapi import APIRouter, UploadFile, File
from pypdf import PdfReader
import io, json
from app.database import get_conn
from app.embeddings import get_embedding, chunk_text

router = APIRouter()

@router.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    content = await file.read()

    reader = PdfReader(io.BytesIO(content))
    text = " ".join(page.extract_text() for page in reader.pages)

    chunks = chunk_text(text)

    conn = get_conn()
    cur = conn.cursor()

    for i, chunk in enumerate(chunks):
        embedding = get_embedding(chunk)
        metadata = json.dumps({"filename": file.filename, "chunk": i})
        cur.execute(
            "INSERT INTO documents (filename, chunk_index, content, embedding, metadata) VALUES (%s, %s, %s, %s, %s)",
            (file.filename, i, chunk, json.dumps(embedding), metadata)
        )

    conn.commit()
    cur.close()
    conn.close()

    return {"message": f"Uploaded {len(chunks)} chunks from {file.filename}"}