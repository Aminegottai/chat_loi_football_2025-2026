import os
import requests
import time
import re
import math
import hashlib

class Embeddings:
    def __init__(self):
        self.provider = os.getenv("EMBEDDINGS_PROVIDER","groq")
        self.groq_key = os.getenv("GROQ_API_KEY")
        self.groq_url = os.getenv("GROQ_EMBEDDINGS_URL")
        self.groq_embedding_model = os.getenv("GROQ_EMBEDDING_MODEL", "text-embedding-3-small")
        self.local_dim = int(os.getenv("LOCAL_EMBEDDING_DIM", "1536"))

    def embed_text(self, text):
        return self.embed_texts([text])[0]

    def embed_texts(self, texts):
        if self.provider == "local":
            return self._embed_local(texts)
        return self._embed_groq(texts)

    def _embed_local(self, texts):
        embeddings = []
        for text in texts:
            vec = [0.0] * self.local_dim
            tokens = re.findall(r"[\wÀ-ÿ']+", (text or "").lower())
            # Use unigrams and bigrams for a basic but stable semantic signal.
            features = tokens + [f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens) - 1)]
            for feat in features:
                h = hashlib.md5(feat.encode("utf-8")).digest()
                idx = int.from_bytes(h[:4], "little") % self.local_dim
                sign = 1.0 if (h[4] & 1) == 0 else -1.0
                vec[idx] += sign
            norm = math.sqrt(sum(v * v for v in vec))
            if norm > 0:
                vec = [v / norm for v in vec]
            embeddings.append(vec)
        return embeddings

    def _embed_groq(self, texts):
        if not self.groq_url or not self.groq_key:
            raise RuntimeError("GROQ_EMBEDDINGS_URL and GROQ_API_KEY must be set")
        url = self.groq_url.rstrip("/")
        headers = {"Authorization": f"Bearer {self.groq_key}", "Content-Type": "application/json"}
        payload = {"input": texts, "model": self.groq_embedding_model}
        r = requests.post(url, json=payload, headers=headers, timeout=60)
        r.raise_for_status()
        data = r.json()
        # expected: data["data"][i]["embedding"]
        embeddings = []
        for item in data.get("data", []):
            emb = item.get("embedding")
            if emb is None:
                # try alternative field
                emb = item.get("vector") or item.get("embedding_vector")
            embeddings.append(emb)
        return embeddings