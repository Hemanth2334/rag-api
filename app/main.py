from fastapi import FastAPI
from dotenv import load_dotenv
from app.database import init_db
from app.routes.upload import router as upload_router
from app.routes.query import router as query_router

load_dotenv()

app = FastAPI(title="RAG Q&A API")

@app.on_event("startup")
def startup():
    init_db()

app.include_router(upload_router)
app.include_router(query_router)

@app.get("/")
def root():
    return {"status": "running"}