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
    && rm -rf /var/lib/apt/lists/*

# On copie d'abord requirements pour profiter du cache Docker si le fichier ne change pas
COPY requirements.txt ./
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY . .

# Pré-télécharger Silero VAD au build (startup plus rapide)
# Évite que le container télécharge le modèle au premier lancement en prod
RUN python -c "from livekit.plugins import silero; silero.VAD.load()"
RUN python -m spacy download fr_core_news_md

# Mode production LiveKit Agents
CMD ["python", "-m", "entrypoints.worker", "start"]
