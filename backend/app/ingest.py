import argparse
from .pdf_chunker import parse_pdf_to_sections, sections_to_chunks
from .embeddings import Embeddings
from .vector_store import FaissStore
import os
from dotenv import load_dotenv
from pathlib import Path

load_dotenv(Path(__file__).resolve().parents[2] / ".env", override=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", required=True, help="path to pdf")
    parser.add_argument("--max-words", type=int, default=400)
    parser.add_argument("--overlap", type=int, default=60)
    args = parser.parse_args()

    pdf = args.pdf
    print("Parsing PDF ...")
    sections = parse_pdf_to_sections(pdf)
    chunks = sections_to_chunks(sections, max_words=args.max_words, overlap=args.overlap, source_pdf=pdf)
    print(f"Found {len(chunks)} chunks; computing embeddings ...")

    emb = Embeddings()
    store = FaissStore()
    texts = [c["text"] for c in chunks]
    vectors = emb.embed_texts(texts)
    # if returned embeddings have a length different, update store.dim
    if vectors and hasattr(store, "dim") and len(vectors[0]) != store.dim:
        store.dim = len(vectors[0])

    points=[]
    for c, v in zip(chunks, vectors):
        meta = {
            "section_title": c["section_title"],
            "page_start": c["page_start"],
            "page_end": c["page_end"],
            "source_pdf": c["source_pdf"],
            "text": c["text"],
        }
        points.append({"id": c["id"], "vector": v, "payload": meta})
    print("Upserting to FAISS ...")
    store.upsert_points(points)
    print("Indexation terminée.")

if __name__ == "__main__":
    main()