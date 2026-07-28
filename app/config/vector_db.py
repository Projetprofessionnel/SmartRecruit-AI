from __future__ import annotations

import os
import logging
from pathlib import Path
from typing import Optional, Dict, Any, Tuple

import chromadb
from chromadb.api import ClientAPI
from chromadb.api.models.Collection import Collection
from dotenv import load_dotenv

logger = logging.getLogger("smartrecrut-ai-agent")

# Charge automatiquement le fichier .env à la racine du projet
_env_path = Path(__file__).resolve().parent.parent.parent / ".env"
if _env_path.exists():
    load_dotenv(dotenv_path=_env_path)

# Collection à utiliser pour stocker les CV et permettre le matching sémantique.
CV_COLLECTION_NAME = "cv_embeddings"

_DEFAULT_CHROMA_PERSIST_DIR = "./chroma_db"


# ── Singleton global du client ChromaDB ────────────────────────────────
# IMPORTANT : ChromaDB crée un cache mémoire PAR INSTANCE de client.
# Si upsert écrit via un client A et query lit via un client B,
# le client B ne voit PAS les données écrites par A.
# => TOUT le code doit utiliser le MÊME client singleton.
#
# La collection, en revanche, est résolue à chaque appel via
# get_or_create_collection(name=collection_name) sur le client singleton.
# Cela permet de travailler avec plusieurs collections (cv_embeddings,
# eval_benchmarks, etc.) sans conflit.
# ────────────────────────────────────────────────────────────────────────
_CHROMA_CLIENT: Optional[ClientAPI] = None


def get_chroma_persist_dir() -> str:
    """
    Répertoire persistant ChromaDB.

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
      - Si CHROMA_HOST est défini dans l'environnement, utilise HttpClient
        pour se connecter à un serveur ChromaDB distant.

    Mode local (persistant):
      - Sinon, utilise PersistentClient avec stockage sur disque local.
    """
    chroma_config = get_chroma_config()

    if chroma_config:
        logger.info(
            "Connexion ChromaDB cloud : host=%s, tenant=%s, database=%s",
            chroma_config["host"], chroma_config["tenant"], chroma_config["database"]
        )
        headers = {}
        if chroma_config["api_key"]:
            headers["X-Chroma-Token"] = chroma_config["api_key"]
        try:
            client = chromadb.HttpClient(
                host=chroma_config["host"], port=443, ssl=True, headers=headers,
                tenant=chroma_config["tenant"], database=chroma_config["database"]
            )
            client.heartbeat()
            logger.info("Client ChromaDB HTTP initialisé et connexion vérifiée (cloud).")
            return client
        except Exception as e:
            logger.error("Échec de la connexion à ChromaDB Cloud: %s", e)
            raise ConnectionError("Impossible de se connecter à ChromaDB Cloud.") from e
    else:
        persist_dir = persist_dir or get_chroma_persist_dir()
        logger.info("Connexion ChromaDB locale : %s", persist_dir)
        client = chromadb.PersistentClient(path=persist_dir)
        logger.info("Client ChromaDB PersistentClient initialisé (local).")
        return client


def get_chroma_client_and_collection(
    client: Optional[ClientAPI] = None,
    collection_name: str = CV_COLLECTION_NAME,
) -> Tuple[ClientAPI, Collection]:
    """
    Fonction UNIQUE pour obtenir le client ET la collection ChromaDB.

    Garanties :
    - Le **client** est un singleton (partagé globalement) pour éviter les
      problèmes de cache mémoire ChromaDB.
    - La **collection** est résolue à chaque appel via get_or_create_collection().
      Cela permet de travailler avec plusieurs collections (cv_embeddings,
      eval_benchmarks, etc.) en toute sécurité.

    Retourne (client, collection) — les deux garantis non-None.
    """
    if client is not None:
        # Mode explicite — l'appelant fournit son propre client
        col = client.get_or_create_collection(name=collection_name)
        return client, col

    # Mode singleton — seul le client est partagé
    global _CHROMA_CLIENT

    if _CHROMA_CLIENT is None:
        logger.info("Initialisation du singleton ChromaDB (client)...")
        _CHROMA_CLIENT = build_chroma_client()
        logger.info("Singleton client ChromaDB prêt.")

    # Résout la collection dynamiquement (permet plusieurs collections)
    collection = _CHROMA_CLIENT.get_or_create_collection(name=collection_name)

    logger.debug(
        "Collection '%s' obtenue sur client singleton (count=%d).",
        collection_name, collection.count(),
    )

    return _CHROMA_CLIENT, collection


def get_cv_collection(
    *,
    client: Optional[ClientAPI] = None,
    collection_name: str = CV_COLLECTION_NAME,
) -> Collection:
    """
    Retourne la collection ChromaDB.

    - Si `client` est fourni, utilise get_or_create_collection dessus.
    - Sinon, utilise le client singleton global et résout la collection
      dynamiquement via collection_name.

    La collection est créée si elle n'existe pas.
    """
    _, collection = get_chroma_client_and_collection(
        client=client,
        collection_name=collection_name,
    )
    return collection


def get_chroma_count(
    client: Optional[ClientAPI] = None,
    collection_name: str = CV_COLLECTION_NAME,
) -> int:
    """
    Retourne le nombre d'éléments dans la collection ChromaDB.
    Par défaut, interroge la collection 'cv_embeddings'.
    """
    try:
        _, collection = get_chroma_client_and_collection(
            client=client,
            collection_name=collection_name,
        )
        return collection.count()
    except Exception as e:
        logger.warning("Impossible de compter ChromaDB: %s", str(e))
        return -1


def reset_chroma_client() -> None:
    """
    Réinitialise le singleton client ChromaDB (utile pour les tests ou le rechargement).
    """
    global _CHROMA_CLIENT
    if _CHROMA_CLIENT is not None:
        try:
            del _CHROMA_CLIENT
        except Exception:
            pass
    _CHROMA_CLIENT = None
    logger.info("Singleton client ChromaDB réinitialisé.")
