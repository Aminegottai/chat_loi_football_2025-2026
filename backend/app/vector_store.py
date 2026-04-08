import os
import pickle
import numpy as np
import re
import unicodedata
import math

try:
    import faiss
except Exception as e:
    raise RuntimeError("Faiss non installé. pip install faiss-cpu") from e

INDEX_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "faiss.index")
META_PATH = INDEX_PATH + ".meta.pkl"

class FaissStore:
    def __init__(self, dim=None):
        os.makedirs(os.path.dirname(INDEX_PATH), exist_ok=True)
        self.dim = dim or 1536
        self.ids = []
        self.payloads = {}
        self.index = None
        if os.path.exists(META_PATH) and os.path.exists(INDEX_PATH):
            try:
                with open(META_PATH, "rb") as fh:
                    meta = pickle.load(fh)
                    self.ids = meta["ids"]
                    self.payloads = meta["payloads"]
                self.index = faiss.read_index(INDEX_PATH)
                self.dim = self.index.d
            except Exception:
                self._create_index(self.dim)
        else:
            self._create_index(self.dim)

    def _create_index(self, dim):
        self.dim = dim
        self.index = faiss.IndexFlatIP(self.dim)

    def _vec_to_np(self, v):
        return np.array(v, dtype="float32").reshape(1, -1)

    def upsert_points(self, points):
        # points: [{"id": id, "vector": vector, "payload": {...}}]
        for p in points:
            pid = str(p["id"])
            payload = p.get("payload", {})
            payload["_vector"] = p["vector"]
            self.payloads[pid] = payload
            if pid not in self.ids:
                self.ids.append(pid)
        # rebuild index fully
        mats = np.vstack([self._vec_to_np(self.payloads[i]["_vector"]) for i in self.ids]).astype("float32")
        # normalize for cosine-like search
        faiss.normalize_L2(mats)
        self.index = faiss.IndexFlatIP(mats.shape[1])
        self.index.add(mats)
        # persist
        faiss.write_index(self.index, INDEX_PATH)
        with open(META_PATH, "wb") as fh:
            pickle.dump({"ids": self.ids, "payloads": self.payloads}, fh)

    def search(self, vector, top_k=4):
        v = np.array(vector, dtype="float32").reshape(1, -1)
        faiss.normalize_L2(v)
        if self.index.ntotal == 0:
            return []
        scores, idxs = self.index.search(v, top_k)
        res=[]
        for score, idx in zip(scores[0], idxs[0]):
            if idx < 0 or idx >= len(self.ids):
                continue
            pid = self.ids[int(idx)]
            payload = self.payloads.get(pid, {})
            res.append({"payload": payload, "score": float(score)})
        return res

    def _normalize(self, text):
        t = (text or "").lower()
        t = unicodedata.normalize("NFKD", t).encode("ascii", "ignore").decode("ascii")
        return t

    def search_lexical(self, query, top_k=8):
        q = self._normalize(query)
        q_terms = re.findall(r"[a-z0-9']+", q)
        stop = {
            "de", "la", "le", "les", "un", "une", "des", "du", "et", "ou", "je", "tu", "il", "elle", "on",
            "est", "suis", "es", "ce", "c", "dans", "en", "sur", "par", "pour", "au", "aux", "avec", "que",
            "qui", "quoi", "mn", "wla", "kn", "ya", "si", "estce", "que"
        }
        q_terms = [t for t in q_terms if len(t) > 2 and t not in stop]
        if not q_terms:
            return []

        # Simple synonym expansion for football-law phrasing variants.
        syn = {
            "tacle": ["tacle", "charge", "fautes", "faute"],
            "derriere": ["derriere", "arriere"],
            "rouge": ["rouge", "expulsion", "exclu", "exclusion"],
            "jaune": ["jaune", "averti", "avertissement"],
            "main": ["main", "bras"],
            "violent": ["violent", "violence", "brutalite"],
        }
        expanded = []
        for t in q_terms:
            expanded.append(t)
            expanded.extend(syn.get(t, []))
        q_terms = list(dict.fromkeys(expanded))

        n_docs = max(1, len(self.ids))
        doc_freq = {t: 0 for t in q_terms}
        docs_terms = {}
        for pid in self.ids:
            payload = self.payloads.get(pid, {})
            text = self._normalize(payload.get("text", ""))
            terms = set(re.findall(r"[a-z0-9']+", text))
            docs_terms[pid] = terms
            for t in q_terms:
                if t in terms:
                    doc_freq[t] += 1

        idf = {t: math.log((n_docs + 1) / (1 + doc_freq[t])) + 1.0 for t in q_terms}

        scored = []
        q_set = set(q_terms)
        for pid in self.ids:
            terms = docs_terms.get(pid, set())
            overlap = q_set & terms
            if not overlap:
                continue
            score = sum(idf[t] for t in overlap)
            scored.append((score, pid))

        scored.sort(key=lambda x: x[0], reverse=True)
        res = []
        for score, pid in scored[:top_k]:
            payload = self.payloads.get(pid, {})
            res.append({"payload": payload, "score": float(score)})
        return res