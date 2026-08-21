# Image de base légère pour garder un container petit
FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app
ENV PIP_NO_CACHE_DIR=1

# Dépendances système : ffmpeg pour le traitement audio, build-essential pour compiler certains packages python
RUN apt-get update -o Acquire::ForceIPv4=true && \
    apt-get upgrade -y --no-install-recommends && \
    apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    build-essential \
    poppler-utils \
    && rm -rf /var/lib/apt/lists/*

# On copie d'abord requirements pour profiter du cache Docker si le fichier ne change pas
# HF_TOKEN pour télécharger les modèles sans rate-limit pendant le build
ARG HF_TOKEN
ENV HF_TOKEN=${HF_TOKEN}

COPY requirements.txt ./

# Séparation des installations pour résilience réseau :
# 1) pip + dépendances légères (sans torch/sentence-transformers)
# 2) torch CPU-only (évite 1 GB de packages GPU inutiles)
# 3) sentence-transformers (dépend de torch)
# 4) reste des dépendances (spacy, chromadb, etc.)

RUN pip install --upgrade pip && \
    pip install --no-cache-dir \
        livekit-agents>=1.5.7 \
        livekit-plugins-deepgram>=1.5.7 \
        livekit-plugins-groq>=1.5.7 \
        livekit-plugins-openai>=1.5.7 \
        livekit-plugins-cartesia>=1.5.7 \
        livekit-plugins-elevenlabs>=1.5.7 \
        livekit-plugins-silero>=1.5.7 \
        livekit-api>=0.4.0 \
        python-dotenv \
        PyMuPDF>=1.24.0 \
        pdfminer.six>=20221105 \
        google-genai>=1.3.0 \
        pdf2image>=1.16.3 \
        redis>=5.0.0 \
        motor>=3.3.0 \
        pydantic>=2.0.0 \
        python-multipart \
        fastapi \
        uvicorn \
        joblib>=1.3.0 \
        reportlab>=4.0.0 \
    && pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
        torch>=1.11.0 \
    && pip install --no-cache-dir \
        sentence-transformers>=2.2.2 \
        chromadb>=0.5.0 \
        spacy>=3.7.0 \
        langgraph>=0.0.20 \
        langchain-core>=0.1.0

COPY . .

# Variable d'environnement pour le cache huggingface (AVANT le téléchargement)
ENV HF_HOME=/root/.cache/huggingface
ENV SENTENCE_TRANSFORMERS_HOME=/root/.cache/huggingface

# Pré-télécharger les modèles au build (startup plus rapide)
# Évite que le container télécharge au premier lancement en prod

# Silero VAD (LiveKit)
RUN python -c "from livekit.plugins import silero; silero.VAD.load()"

# Sentence-transformers all-MiniLM-L6-v2 (embeddings sémantiques)
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"

# Mode production LiveKit Agents
CMD ["python", "-m", "entrypoints.worker", "start"]
