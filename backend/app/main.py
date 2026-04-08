from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from .rag import RagService
from pydantic import BaseModel
from dotenv import load_dotenv
from pathlib import Path

load_dotenv(Path(__file__).resolve().parents[2] / ".env", override=True)

app = FastAPI(title="Lois Football Chatbot - RAG (Groq + FAISS)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

rag = RagService()

class ChatRequest(BaseModel):
    question: str
    top_k: int = 4

@app.post("/chat")
async def chat(req: ChatRequest):
    if not req.question:
        raise HTTPException(status_code=400, detail="question required")
    resp = await rag.answer(req.question, top_k=req.top_k)
    return resp

@app.get("/health")
def health():
    return {"status": "ok"}