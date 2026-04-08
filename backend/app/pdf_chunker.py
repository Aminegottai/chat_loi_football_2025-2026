import fitz
import re, uuid

TITLE_REGEXES = [
    re.compile(r'^\s*(LOI|Loi|Law|LOI\s+\d+)', re.IGNORECASE),
    re.compile(r'^\s*Article\s+\d+', re.IGNORECASE),
    re.compile(r'^\s*Titre\s+[IVXLC]+', re.IGNORECASE),
    re.compile(r'^\s*CHAPITRE\s+', re.IGNORECASE),
]

def extract_blocks_with_font(page):
    blocks=[]
    d = page.get_text("dict")
    for block in d.get("blocks", []):
        parts=[]
        sizes=[]
        for line in block.get("lines", []):
            line_text=""
            for span in line.get("spans", []):
                line_text += span.get("text","")
                sizes.append(span.get("size",0))
            if line_text.strip():
                parts.append(line_text.strip())
        if parts:
            median_font = sorted(sizes)[len(sizes)//2] if sizes else 0
            blocks.append(("\n".join(parts), median_font))
    return blocks

def is_heading(text, font_size, median_size):
    if not text: return False
    stripped = text.strip()
    if not stripped: return False
    for rx in TITLE_REGEXES:
        if rx.search(stripped):
            return True
    if font_size >= median_size * 1.15 and len(stripped.split()) < 12:
        return True
    words = stripped.split()
    if len(words) <= 8 and stripped == stripped.upper() and any(c.isalpha() for c in stripped):
        return True
    return False

def parse_pdf_to_sections(pdf_path):
    doc = fitz.open(pdf_path)
    all_sizes=[]
    page_blocks=[]
    for p in doc:
        blocks = extract_blocks_with_font(p)
        page_blocks.append(blocks)
        for (_,fs) in blocks:
            if fs and fs>0:
                all_sizes.append(fs)
    median_size = sorted(all_sizes)[len(all_sizes)//2] if all_sizes else 0
    sections=[]
    current = {"title": None, "start_page": 1, "end_page": 1, "texts": [], "raw_headings": []}
    for page_idx, blocks in enumerate(page_blocks, start=1):
        page_has_text=False
        for (text, fs) in blocks:
            page_has_text=True
            for line in text.splitlines():
                if is_heading(line, fs, median_size):
                    if current["texts"]:
                        current["end_page"] = page_idx
                        sections.append(current)
                        current = {"title": None, "start_page": page_idx, "end_page": page_idx, "texts": [], "raw_headings": []}
                    if not current["title"]:
                        current["title"] = line.strip()
                    current["raw_headings"].append({"page": page_idx, "heading": line.strip(), "font": fs})
                else:
                    current["texts"].append({"page": page_idx, "line": line})
        if page_has_text:
            current["end_page"] = page_idx
    if current["texts"]:
        sections.append(current)
    merged=[]
    for sec in sections:
        text_join = " ".join([l["line"] for l in sec["texts"]])
        sec_len = len(text_join.split())
        if not sec.get("title") and merged and sec_len < 200:
            prev = merged[-1]
            prev["end_page"] = sec["end_page"]
            prev["texts"].extend(sec["texts"])
        else:
            merged.append(sec)
    for m in merged:
        m["text"] = "\n".join([l["line"] for l in m["texts"]]).strip()
        m["word_count"] = len(m["text"].split())
        if not m.get("title"):
            m["title"] = " ".join(m["text"].split()[:6]) + ("..." if m["word_count"]>6 else "")
        m["id"] = str(uuid.uuid4())
    return merged

def chunk_text_by_words(text, max_words=400, overlap=60):
    words = text.split()
    if not words:
        return []
    chunks=[]
    i=0
    idx=0
    while i < len(words):
        chunk_words = words[i:i+max_words]
        chunk = " ".join(chunk_words)
        chunks.append({"chunk_id": idx, "text": chunk, "start_word": i, "end_word": min(i+max_words, len(words))})
        idx+=1
        if i + max_words >= len(words):
            break
        i = i + max_words - overlap
    return chunks

def sections_to_chunks(sections, max_words=400, overlap=60, source_pdf="unknown"):
    chunks=[]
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