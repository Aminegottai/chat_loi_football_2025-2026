import os
import requests
import re
from .embeddings import Embeddings
from .vector_store import FaissStore
from typing import List

class RagService:
    def __init__(self):
        self.emb = Embeddings()
        self.store = FaissStore()  # FAISS local
        self.groq_key = os.getenv("GROQ_API_KEY")
        self.groq_llm_url = os.getenv("GROQ_LLM_URL")
        self.groq_llm_model = os.getenv("GROQ_LLM_MODEL", "llama-3.1-8b-instant")
        self.provider = os.getenv("EMBEDDINGS_PROVIDER","groq")

    async def answer(self, question: str, top_k: int = 4):
        route = self._route_question(question)
        if route == "greeting":
            return {
                "answer": "Salam! Je peux t'aider sur les lois du football d'apres le PDF. Pose ta question (ex: tacle par derriere, main, hors-jeu, penalty).",
                "sources": []
            }
        if route == "smalltalk":
            return {
                "answer": "Je suis surtout la pour repondre aux questions sur les lois du football d'apres le PDF. Envoie une question precise sur une regle et je te reponds avec sources.",
                "sources": []
            }

        try:
            # compute embedding for the question
            q_emb = self.emb.embed_text(question)
            vec_results = self.store.search(q_emb, top_k=max(8, top_k * 2))
            lex_results = self.store.search_lexical(question, top_k=max(8, top_k * 2))

            # Merge by text identity with weighted score.
            merged = {}
            for r in vec_results:
                key = r.get("payload", {}).get("text", "")
                if not key:
                    continue
                merged[key] = {
                    "payload": r["payload"],
                    "vscore": float(r.get("score", 0.0)),
                    "lscore": 0.0,
                }
            for r in lex_results:
                key = r.get("payload", {}).get("text", "")
                if not key:
                    continue
                if key not in merged:
                    merged[key] = {"payload": r["payload"], "vscore": 0.0, "lscore": 0.0}
                merged[key]["lscore"] = max(merged[key]["lscore"], float(r.get("score", 0.0)))

            # Normalize lexical score range and rank.
            max_l = max([x["lscore"] for x in merged.values()] + [1.0])
            ranked = []
            for x in merged.values():
                hybrid_score = 0.65 * x["vscore"] + 0.35 * (x["lscore"] / max_l)
                ranked.append({"payload": x["payload"], "score": hybrid_score})
            ranked.sort(key=lambda x: x["score"], reverse=True)

            context_texts=[]
            min_score = float(os.getenv("MIN_RETRIEVAL_SCORE", "0.14"))
            q_terms = set(re.findall(r"[\wÀ-ÿ']+", question.lower()))
            stop_words = {
                "de", "la", "le", "les", "un", "une", "des", "du", "et", "ou", "je", "tu", "il", "elle", "on",
                "est", "suis", "es", "ce", "c", "dans", "en", "sur", "par", "pour", "au", "aux", "avec", "que",
                "qui", "quoi", "mn", "wla", "kn", "ya", "si"
            }
            q_terms = {t for t in q_terms if len(t) > 2 and t not in stop_words}
            for i, r in enumerate(ranked, start=1):
                if r["score"] < min_score:
                    continue
                p = r["payload"]
                excerpt = p.get("text","")[:1000]
                ex_terms = set(re.findall(r"[\wÀ-ÿ']+", excerpt.lower()))
                if q_terms and not (q_terms & ex_terms):
                    continue
                meta = f"{p.get('section_title','')} (p. {p.get('page_start')}-{p.get('page_end')})"
                context_texts.append({"idx": i, "meta": meta, "text": excerpt, "score": r["score"]})
                if len(context_texts) >= top_k:
                    break

            if not context_texts:
                return {
                    "answer": "Pas clair d'apres le texte officiel avec les extraits trouves. Reformule la question (ex: faute grossiere, jeu dangereux, tacle par derriere) pour une reponse plus precise.",
                    "sources": []
                }

            prompt = self._build_prompt(question, context_texts)
            answer = self._call_llm(prompt)
            return {"answer": answer, "sources": context_texts}
        except requests.RequestException:
            # Fallback mode when embeddings endpoint is unavailable.
            fallback_prompt = (
                "Tu es un assistant utile. Réponds brièvement en français tunisien familier. "
                "Si tu n'es pas sûr, dis-le clairement.\n\n"
                f"Question: {question}"
            )
            try:
                answer = self._call_llm(fallback_prompt)
                return {"answer": answer, "sources": []}
            except requests.RequestException:
                return {
                    "answer": "Service externe indisponible (Groq). Vérifie la connexion Internet/DNS puis réessaie.",
                    "sources": []
                }
        except Exception as e:
            return {
                "answer": f"Erreur serveur: {str(e)}",
                "sources": []
            }

    def _route_question(self, question: str) -> str:
        q = (question or "").strip().lower()
        if not q:
            return "smalltalk"

        # Basic greeting detection for better UX.
        greetings = {
            "salut", "bonjour", "bonsoir", "salam", "slm", "hello", "hi", "coucou", "yo"
        }
        if q in greetings:
            return "greeting"

        # If no football-law intent words are present, treat as small talk.
        law_terms = {
            "loi", "football", "faute", "fautes", "carton", "rouge", "jaune", "penalty", "penalti",
            "hors", "jeu", "horsjeu", "arbitre", "tacle", "main", "coup", "franc", "exclusion",
            "expulsion", "gardien", "corner", "touche", "offside"
        }
        terms = set(re.findall(r"[\wÀ-ÿ']+", q))
        if not (terms & law_terms):
            return "smalltalk"

        return "law"

    def _build_prompt(self, question: str, contexts: List[dict]) -> str:
        header = ("Tu es un assistant spécialisé dans les Lois du Football (texte officiel IFAB/FIFA en français). "
                  "Réponds en tunisien-français familier (clair et bref). Utilise SEULEMENT les extraits fournis ci-dessous. "
                  "Cite la source en indiquant la section et les pages. Si le texte n'est pas clair, dis 'Pas clair d'après le texte officiel'. "
                  "Ne donne pas de conseil disciplinaire officiel. Termine par: 'Je suis pas une autorité officielle — pour décision officielle, consulte l'arbitre ou le texte officiel.'\n\n")
        ctx_lines=[]
        for c in contexts:
            ctx_lines.append(f"[{c['idx']}] {c['meta']}:\n\"{c['text']}\"\n")
        ctx = "\n".join(ctx_lines)
        prompt = f"{header}Extraits:\n{ctx}\nQuestion: {question}\nRéponds en tunisien-français, 1-2 paragraphes max, cite les extraits utilisés (ex: [source 1])."
        return prompt

    def _call_llm(self, prompt: str) -> str:
        if not self.groq_llm_url or not self.groq_key:
            return "Groq LLM non configuré. Ajoute GROQ_LLM_URL et GROQ_API_KEY dans .env"
        url = self.groq_llm_url.rstrip("/")
        headers = {"Authorization": f"Bearer {self.groq_key}", "Content-Type": "application/json"}
        payload = {
            "model": self.groq_llm_model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 512,
            "temperature": 0.2,
        }
        r = requests.post(url, json=payload, headers=headers, timeout=60)
        r.raise_for_status()
        j = r.json()
        # parse common response shapes
        text = ""
        if "choices" in j and len(j["choices"])>0:
            text = j["choices"][0].get("message", {}).get("content", "") or j["choices"][0].get("text", "")
        elif "output" in j:
            # sometimes output is list/str
            out = j.get("output")
            if isinstance(out, list):
                text = " ".join([str(x) for x in out])
            else:
                text = str(out)
        else:
            text = str(j)
        return text