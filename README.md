# Chatbot "Lois du Football" — Sans Docker (Groq + FAISS)

But :
- Indexer ton PDF FR (124 pages) en "sous-pages" contextuelles.
- Utiliser Groq API pour embeddings + génération.
- FAISS local pour index vectoriel (pas de Qdrant).
- UI simple React (Vite) en front.

Prérequis :
- Python 3.10+
- Node 18+
- pip
- Git (optionnel)
- Clé(s) et URL Groq (GROQ_API_KEY, GROQ_EMBEDDINGS_URL, GROQ_LLM_URL)
- PDF : place `Laws_of_the_Game_fr.pdf` dans `backend/data/`

Installation et exécution (sans Docker) :
1. Cloner / copier le projet, puis créer l'environnement Python :
   python -m venv .venv
   source .venv/bin/activate   # mac/linux
   .venv\Scripts\activate      # windows (cmd / PowerShell variant)

2. Installer dépendances :
   pip install -r backend/requirements.txt
   pip install faiss-cpu numpy   # Faiss local (ou conda alternative si pip échoue)

3. Configurer variables :
   cp .env.example .env
   Édite `.env` et renseigne :
     GROQ_API_KEY=...
     GROQ_EMBEDDINGS_URL=https://api.groq.ai/v1/embeddings
     GROQ_LLM_URL=https://api.groq.ai/v1/completions
     EMBEDDINGS_PROVIDER=groq

4. Placer le PDF :
   backend/data/Laws_of_the_Game_fr.pdf

5. Ingestion (parser + embeddings + indexation FAISS) :
   python backend/app/ingest.py --pdf backend/data/Laws_of_the_Game_fr.pdf

6. Lancer le backend :
   uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload

7. Lancer le frontend :
   cd frontend
   npm install
   npm run dev
   Ouvre http://localhost:5173

API test (exemple) :
curl -s -X POST http://localhost:8000/chat -H "Content-Type: application/json" \
  -d '{"question":"Est-ce qu’un tacle par derrière est rouge direct ?","top_k":4}'

Avertissement :
- Le chatbot cite les extraits et n’est pas une autorité officielle.
- Vérifie le format exact des réponses Groq et adapte les noms de champs si nécessaire.