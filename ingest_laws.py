# Extrait minimal : ouvrir un PDF, chunker le texte, créer embeddings (Groq) et push vers Qdrant.
# REMARQUE: installer pdfplumber, requests, qdrant-client
import os
import pdfplumber
import requests
from qdrant_client import QdrantClient
from qdrant_client.http import models as rest

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_EMBEDDINGS_URL = os.getenv("GROQ_EMBEDDINGS_URL", "https://api.groq.ai/v1/embeddings")
GROQ_EMBEDDINGS_MODEL = os.getenv("GROQ_EMBEDDINGS_MODEL", "groq-embedding-1")
PDF_PATH = "Laws_of_the_Game.pdf"
CHUNK_SIZE = 800  # tokens approx

qdrant = QdrantClient(url="http://localhost:6333")  # config Qdrant


def embed_texts(texts):
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is required")
    headers = {"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"}
    payload = {"model": GROQ_EMBEDDINGS_MODEL, "input": texts}
    response = requests.post(GROQ_EMBEDDINGS_URL, json=payload, headers=headers, timeout=60)
    response.raise_for_status()
    data = response.json()
    vectors = []
    for item in data.get("data", []):
        emb = item.get("embedding")
        if emb is None:
            emb = item.get("vector") or item.get("embedding_vector")
        vectors.append(emb)
    return vectors

def chunk_text(text, size=CHUNK_SIZE):
    words = text.split()
    chunks = []
    for i in range(0, len(words), size//2):
        chunks.append(" ".join(words[i:i+size]))
    return chunks

def extract_and_index(pdf_path):
    docs = []
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            # simple segmentation by paragraph:
            paras = [p.strip() for p in text.split("\n\n") if p.strip()]
            for p in paras:
                for chunk in chunk_text(p):
                    docs.append({"text": chunk, "page": i, "source": pdf_path})
    # embeddings batch
    texts = [d["text"] for d in docs]
    vectors = embed_texts(texts)
    # push to Qdrant (example collection)
    qdrant.recreate_collection(collection_name="laws", vectors_config=rest.VectorParams(size=len(vectors[0]), distance=rest.Distance.COSINE))
    points = []
    for idx, (vec, doc) in enumerate(zip(vectors, docs)):
        points.append(rest.PointStruct(id=idx, vector=vec, payload=doc))
    qdrant.upsert("laws", points)
    print(f"Indexed {len(points)} chunks.")

if __name__ == "__main__":
    extract_and_index(PDF_PATH)