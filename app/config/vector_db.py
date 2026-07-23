from __future__ import annotations

import os
import logging
from pathlib import Path
from typing import Optional, Dict, Any

import chromadb
from chromadb.api import ClientAPI
from chromadb.api.models.Collection import Collection
from chromadb.config import Settings
from dotenv import load_dotenv

logger = logging.getLogger("smartrecrut-ai-agent")

# Charge automatiquement le fichier .env à la racine du projet
_env_path = Path(__file__).resolve().parent.parent.parent / ".env"
if _env_path.exists():
    load_dotenv(dotenv_path=_env_path)

# Collection à utiliser pour stocker les CV et permettre le matching sémantique.
CV_COLLECTION_NAME = "cv_embeddings"

_DEFAULT_CHROMA_PERSIST_DIR = "./data/chroma_db"


def get_chroma_persist_dir() -> str:
    """
    Répertoire persistant ChromaDB (utilisé uniquement en mode PersistentClient).

    Override via env:
      - CHROMA_PERSIST_DIR
    """
    return os.getenv("CHROMA_PERSIST_DIR", _DEFAULT_CHROMA_PERSIST_DIR)


def get_chroma_config() -> Optional[Dict[str, Any]]:
    """
    Récupère la configuration pour le client ChromaDB Cloud depuis les variables d'environnement.
    Retourne un dictionnaire de configuration ou None si CHROMA_HOST n'est pas défini.
    """
    host = os.getenv("CHROMA_HOST")
    if not host:
        return None

    config = {
        "host": host,
        "api_key": os.getenv("CHROMA_API_KEY"),
        "tenant": os.getenv("CHROMA_TENANT", "default_tenant"),
        "database": os.getenv("CHROMA_DATABASE", "default_database"),
    }
    return config




def build_chroma_client(persist_dir: Optional[str] = None) -> ClientAPI:
    """
    Construit un client ChromaDB.
    
    Mode cloud (HTTP):
      - Si CHROMA_URL est défini dans l'environnement, utilise HttpClient
        pour se connecter à un serveur ChromaDB distant.
      - Optionnellement CHROMA_API_KEY pour l'authentification.
    
    Mode local (persistant):
      - Sinon, utilise PersistentClient avec stockage sur disque local.
    """
    chroma_config = get_chroma_config()
    
    if chroma_config:
        # Mode cloud — connexion HTTP à un serveur ChromaDB distant
        logger.info(
            "Connexion ChromaDB cloud : host=%s, tenant=%s, database=%s",
            chroma_config["host"], chroma_config["tenant"], chroma_config["database"]
        )
        
        headers = {}
        if chroma_config["api_key"]:
            # Nouveau format d'authentification pour ChromaDB Cloud
            headers["X-Chroma-Token"] = chroma_config["api_key"]

        try:
            client = chromadb.HttpClient(
                host=chroma_config["host"], port=443, ssl=True, headers=headers,
                tenant=chroma_config["tenant"], database=chroma_config["database"]
            )
            # Vérifie la connectivité en demandant la version du serveur
            client.heartbeat()
            logger.info("Client ChromaDB HTTP initialisé et connexion vérifiée (cloud).")
            return client
        except Exception as e:
            logger.error("Échec de la connexion à ChromaDB Cloud: %s", e)
            logger.error("Veuillez vérifier vos variables d'environnement CHROMA_HOST, CHROMA_API_KEY, etc.")
            raise ConnectionError("Impossible de se connecter à ChromaDB Cloud.") from e
    else:
        # Mode local — stockage persistant sur disque
        persist_dir = persist_dir or get_chroma_persist_dir()
        logger.info("Connexion ChromaDB locale : %s", persist_dir)
        settings = Settings(
            is_persistent=True,
            persist_directory=persist_dir,
        )
        client = chromadb.PersistentClient(path=persist_dir, settings=settings)
        logger.info("Client ChromaDB PersistentClient initialisé (local).")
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
