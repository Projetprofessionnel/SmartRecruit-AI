from __future__ import annotations

import os
import logging
from typing import Optional

import chromadb
from chromadb.api import ClientAPI
from chromadb.api.models.Collection import Collection
from chromadb.config import Settings

logger = logging.getLogger("recruteur-agent")

# Collection à utiliser pour stocker les CV et permettre le matching sémantique.
CV_COLLECTION_NAME = "cv_collection"

_DEFAULT_CHROMA_PERSIST_DIR = "./chroma_db"


def get_chroma_persist_dir() -> str:
    """
    Répertoire persistant ChromaDB.

    Par défaut :
      - ./chroma_db (relatif à la racine du repo)

    Override via env:
      - CHROMA_PERSIST_DIR
    """
    return os.getenv("CHROMA_PERSIST_DIR", _DEFAULT_CHROMA_PERSIST_DIR)


def build_chroma_client(persist_dir: Optional[str] = None) -> ClientAPI:
    """
    Construit un client ChromaDB persistant.

    IMPORTANT :
    - On s'appuie sur PersistentClient pour conserver les embeddings entre les runs.
    - Cette fonction ne fait pas d'init "lazy" ailleurs : on veut que le pipeline soit autonome.
    """
    persist_dir = persist_dir or get_chroma_persist_dir()

    # Settings: persist explicite, path de stockage sur disque.
    settings = Settings(
        is_persistent=True,
        persist_directory=persist_dir,
    )

    client = chromadb.PersistentClient(path=persist_dir, settings=settings)
    return client


def get_cv_collection(
    *,
    client: Optional[ClientAPI] = None,
    collection_name: str = CV_COLLECTION_NAME,
) -> Collection:
    """
    Retourne la collection ChromaDB (la crée si elle n'existe pas).

    Contrat:
    - collection créée côté Chroma avec une dimension d'embedding implicite
      (elle sera fixée lors du premier add/embedding).
    """
    effective_client = client if client is not None else build_chroma_client()

    try:
        # get_or_create : safe pour démarrage autonome.
        return effective_client.get_or_create_collection(name=collection_name)
    except Exception as e:
        logger.error("Chroma get_or_create_collection failed: %s", str(e))
        raise
