#!/usr/bin/env python3
"""
Ingestion + contextual chunking for a Laws-of-the-Game PDF (French).
Outputs a JSONL: one chunk per line with metadata.

Dependencies:
  pip install pymupdf tqdm regex
Usage:
  python ingest_pdf_chunker.py --pdf Laws_fr.pdf --out chunks.jsonl --max-words 400 --overlap 60
"""
import fitz  # PyMuPDF
import argparse
import json
import re
from tqdm import tqdm
from collections import defaultdict
import math
import uuid

TITLE_REGEXES = [
    re.compile(r'^\s*(LOI|Loi|Law|LOIS|LOIS DE|LOI\s+\d+)', re.IGNORECASE),
    re.compile(r'^\s*Article\s+\d+', re.IGNORECASE),
    re.compile(r'^\s*Titre\s+[IVXLC]+', re.IGNORECASE),
    re.compile(r'^\s*CHAPITRE\s+', re.IGNORECASE),
]

def is_heading(text, font_size, median_size):
    # Heuristic: large font-size OR matches title patterns OR short uppercase line
    if not text:
        return False
    stripped = text.strip()
    if len(stripped) == 0:
        return False
    # regex matches
    for rx in TITLE_REGEXES:
        if rx.search(stripped):
            return True
    # large font heuristic
    if font_size >= median_size * 1.15 and len(stripped.split()) < 12:
        return True
    # uppercase short lines (likely headings)
    words = stripped.split()
    if len(words) <= 8 and stripped == stripped.upper() and any(c.isalpha() for c in stripped):
        return True
    return False

def extract_blocks_with_font(page):
    """
    Return list of (text, font_size) for blocks on the page.
    Use page.get_text("dict") to get spans with sizes.
    """
    blocks = []
    d = page.get_text("dict")
    for block in d.get("blocks", []):
        # we gather line-level text and approximate font size as max span size in the block
        block_text_parts = []
        font_sizes = []
        for line in block.get("lines", []):
            line_text = ""
            for span in line.get("spans", []):
                line_text += span.get("text", "")
                font_sizes.append(span.get("size", 0))
            if line_text.strip():
                block_text_parts.append(line_text.strip())
        if block_text_parts:
            text = "\n".join(block_text_parts)
            median_font = sorted(font_sizes)[len(font_sizes)//2] if font_sizes else 0
            blocks.append((text, median_font))
    return blocks

def chunk_text_by_words(text, max_words=400, overlap=60):
    words = text.split()
    if not words:
        return []
    chunks = []
    i = 0
    idx = 0
    while i < len(words):
        chunk_words = words[i:i+max_words]
        chunk = " ".join(chunk_words)
        chunks.append({"chunk_id": idx, "text": chunk, "start_word": i, "end_word": min(i+max_words, len(words))})
        idx += 1
        if i + max_words >= len(words):
            break
        i = i + max_words - overlap
    return chunks

def parse_pdf_to_sections(pdf_path):
    doc = fitz.open(pdf_path)
    # gather all font sizes to compute a median to compare headings
    all_sizes = []
    page_blocks = []
    for p in doc:
        blocks = extract_blocks_with_font(p)
        page_blocks.append(blocks)
        for (_, fs) in blocks:
            if fs and fs > 0:
                all_sizes.append(fs)
    median_size = sorted(all_sizes)[len(all_sizes)//2] if all_sizes else 0

    sections = []  # each section: {title, start_page, end_page, text}
    current_section = {"title": None, "start_page": 1, "end_page": 1, "texts": [], "raw_headings": []}
    for page_idx, blocks in enumerate(page_blocks, start=1):
        page_has_text = False
        for (text, fs) in blocks:
            page_has_text = True
            # split text by lines to inspect possible headings line by line
            for line in text.splitlines():
                if is_heading(line, fs, median_size):
                    # start a new section if current has content
                    if current_section["texts"]:
                        current_section["end_page"] = page_idx
                        sections.append(current_section)
                        current_section = {"title": None, "start_page": page_idx, "end_page": page_idx, "texts": [], "raw_headings": []}
                    # use heading as section title if not set
                    if not current_section["title"]:
                        current_section["title"] = line.strip()
                    current_section["raw_headings"].append({"page": page_idx, "heading": line.strip(), "font": fs})
                else:
                    current_section["texts"].append({"page": page_idx, "line": line})
        if page_has_text:
            current_section["end_page"] = page_idx
    # push last section
    if current_section["texts"]:
        sections.append(current_section)
    # merge sections with no title into previous if short
    merged = []
    for sec in sections:
        text_join = " ".join([l["line"] for l in sec["texts"]])
        sec_len = len(text_join.split())
        if not sec.get("title") and merged and sec_len < 200:
            # append to previous
            prev = merged[-1]
            prev["end_page"] = sec["end_page"]
            prev["texts"].extend(sec["texts"])
        else:
            merged.append(sec)
    # convert texts to single text
    for m in merged:
        m["text"] = "\n".join([l["line"] for l in m["texts"]]).strip()
        m["word_count"] = len(m["text"].split())
        # fallback title if missing: use first 6 words
        if not m.get("title"):
            m["title"] = " ".join(m["text"].split()[:6]) + ("..." if m["word_count"]>6 else "")
    return merged

def sections_to_chunks(sections, max_words, overlap, source_pdf):
    chunks = []
    for sidx, sec in enumerate(sections):
        sec_text = sec.get("text","")
        sec_title = sec.get("title","")
        page_start = sec.get("start_page", None)
        page_end = sec.get("end_page", None)
        sec_chunks = chunk_text_by_words(sec_text, max_words=max_words, overlap=overlap)
        for c in sec_chunks:
            uid = str(uuid.uuid4())
            payload = {
                "id": uid,
                "section_index": sidx,
                "section_title": sec_title,
                "page_start": page_start,
                "page_end": page_end,
                "source_pdf": source_pdf,
                "text": c["text"],
                "word_start": c["start_word"],
                "word_end": c["end_word"],
            }
            chunks.append(payload)
    return chunks

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", required=True, help="path to PDF")
    parser.add_argument("--out", required=True, help="output JSONL file")
    parser.add_argument("--max-words", type=int, default=400, help="max words per chunk")
    parser.add_argument("--overlap", type=int, default=60, help="overlap words between chunks")
    args = parser.parse_args()

    print(f"Parsing {args.pdf} ...")
    sections = parse_pdf_to_sections(args.pdf)
    print(f"Detected {len(sections)} sections (approx).")
    chunks = sections_to_chunks(sections, max_words=args.max_words, overlap=args.overlap, source_pdf=args.pdf)
    print(f"Generated {len(chunks)} chunks, writing to {args.out} ...")
    with open(args.out, "w", encoding="utf-8") as fh:
        for c in chunks:
            out = {"id": c["id"], "text": c["text"], "metadata": {
                "section_title": c["section_title"],
                "section_index": c["section_index"],
                "page_start": c["page_start"],
                "page_end": c["page_end"],
                "source_pdf": c["source_pdf"],
                "word_start": c["word_start"],
                "word_end": c["word_end"],
            }}
            fh.write(json.dumps(out, ensure_ascii=False) + "\n")
    print("Done.")

if __name__ == "__main__":
    main()