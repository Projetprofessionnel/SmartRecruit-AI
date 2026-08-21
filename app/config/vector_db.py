"""
Configuration et accès à ChromaDB (base vectorielle des CV et benchmarks).

Ce module garantit qu'il n'existe qu'UN SEUL client ChromaDB par processus :

- Le mode cloud (``CHROMA_HOST`` défini) utilise un ``HttpClient`` vers un
  serveur ChromaDB distant.
- Le mode local utilise un ``PersistentClient`` avec stockage sur disque.

Ouvrir plusieurs ``PersistentClient`` sur le même répertoire (SQLite sous-jacent)
provoque des verrous intermittents et des déconnexions apparentes. Toutes les
couches du projet doivent donc passer par le singleton défini ici.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import chromadb
from chromadb.api import ClientAPI
from chromadb.api.models.Collection import Collection
from dotenv import load_dotenv

logger = logging.getLogger("smartrecrut-ai-agent")

# Charge automatiquement le fichier .env à la racine du projet.
_env_path = Path(__file__).resolve().parent.parent.parent / ".env"
if _env_path.exists():
    load_dotenv(dotenv_path=_env_path)

# Collection utilisée pour stocker les CV et permettre le matching sémantique.
CV_COLLECTION_NAME = "cv_embeddings"

_DEFAULT_CHROMA_PERSIST_DIR = "./chroma_db"

# Singleton du client ChromaDB et cache des collections.
_CHROMA_CLIENT: Optional[ClientAPI] = None
_CHROMA_COLLECTIONS: dict[str, Collection] = {}


def get_chroma_persist_dir() -> str:
    """
    Retourne le répertoire persistant ChromaDB.

    Surchargé via la variable d'environnement ``CHROMA_PERSIST_DIR``.
    """
    return os.getenv("CHROMA_PERSIST_DIR", _DEFAULT_CHROMA_PERSIST_DIR)


def get_chroma_config() -> Optional[Dict[str, Any]]:
    """
    Récupère la configuration du client ChromaDB Cloud depuis l'environnement.

    Returns:
        Un dictionnaire de configuration, ou ``None`` si ``CHROMA_HOST``
        n'est pas défini (mode local).
    """
    host = os.getenv("CHROMA_HOST")
    if not host:
        return None

    return {
        "host": host,
        "api_key": os.getenv("CHROMA_API_KEY"),
        "tenant": os.getenv("CHROMA_TENANT", "default_tenant"),
        "database": os.getenv("CHROMA_DATABASE", "default_database"),
    }


def build_chroma_client(persist_dir: Optional[str] = None) -> ClientAPI:
    """
    Construit un client ChromaDB.

    Attention : privilégier ``get_shared_chroma_client()`` ou
    ``get_chroma_client_and_collection()`` qui réutilisent le singleton du
    processus. Créer des clients en boucle sur le même répertoire persistant
    provoque des verrous SQLite.

    - Si ``CHROMA_HOST`` est défini : connexion HTTP vers un serveur distant.
    - Sinon : ``PersistentClient`` avec stockage local sur disque.

    Raises:
        ConnectionError: si la connexion au cloud ChromaDB échoue.
    """
    chroma_config = get_chroma_config()

    if chroma_config:
        logger.info(
            "Connexion ChromaDB cloud : host=%s, tenant=%s, database=%s",
            chroma_config["host"], chroma_config["tenant"], chroma_config["database"],
        )
        headers = {}
        if chroma_config["api_key"]:
            headers["X-Chroma-Token"] = chroma_config["api_key"]
        try:
            client = chromadb.HttpClient(
                host=chroma_config["host"], port=443, ssl=True, headers=headers,
                tenant=chroma_config["tenant"], database=chroma_config["database"],
            )
            client.heartbeat()
            logger.info("Client ChromaDB HTTP initialisé et connexion vérifiée (cloud).")
            return client
        except Exception as e:
            logger.error("Échec de la connexion à ChromaDB Cloud: %s", e)
            raise ConnectionError("Impossible de se connecter à ChromaDB Cloud.") from e

    persist_dir = persist_dir or get_chroma_persist_dir()
    logger.info("Connexion ChromaDB locale : %s", persist_dir)
    client = chromadb.PersistentClient(path=persist_dir)
    logger.info("Client ChromaDB PersistentClient initialisé (local).")
    return client


def get_shared_chroma_client() -> ClientAPI:
    """
    Retourne le client ChromaDB singleton du processus (créé une seule fois).

    C'est le seul chemin recommandé pour obtenir le client : un unique
    ``PersistentClient`` par processus évite les verrous SQLite et les
    déconnexions apparentes de ChromaDB.
    """
    global _CHROMA_CLIENT
    if _CHROMA_CLIENT is None:
        logger.info("Initialisation du singleton ChromaDB (client)...")
        _CHROMA_CLIENT = build_chroma_client()
        logger.info("Singleton client ChromaDB prêt.")
    return _CHROMA_CLIENT


def chroma_heartbeat() -> bool:
    """
    Vérifie la connectivité ChromaDB en réutilisant le client singleton.

    Utilisé par GET /system/status : réutiliser le singleton évite d'ouvrir
    un nouveau ``PersistentClient`` à chaque poll (ce qui verrouillait le
    SQLite sous-jacent).
    """
    try:
        client = get_shared_chroma_client()
        client.heartbeat()
        return True
    except Exception as e:
        logger.warning("ChromaDB heartbeat échoué: %s", str(e))
        return False


def close_chroma_client() -> None:
    """
    Ferme le client singleton et vide le cache des collections.

    À appeler uniquement au shutdown. Après cet appel, le module redevient
    réinitialisable (lazy) : le prochain appel à ``get_shared_chroma_client()``
    créera un nouveau client.
    """
    global _CHROMA_CLIENT
    if _CHROMA_CLIENT is not None:
        try:
            clear = getattr(_CHROMA_CLIENT, "clear_system_cache", None)
            if callable(clear):
                clear()
        except Exception as e:
            logger.debug("clear_system_cache ChromaDB échoué: %s", str(e))
    _CHROMA_CLIENT = None
    _CHROMA_COLLECTIONS.clear()
    logger.info("Singleton client ChromaDB fermé.")


def get_chroma_client_and_collection(
    client: Optional[ClientAPI] = None,
    collection_name: str = CV_COLLECTION_NAME,
) -> Tuple[ClientAPI, Collection]:
    """
    Fonction unique pour obtenir le client ET la collection ChromaDB.

    Garanties :
    - Le client est un singleton partagé globalement.
    - La collection est résolue une seule fois puis mise en cache.

    Returns:
        Tuple (client, collection), les deux garantis non-None.
    """
    if client is not None:
        # Mode explicite : l'appelant fournit son propre client.
        col = client.get_or_create_collection(name=collection_name)
        return client, col

    # Mode singleton : seul le client est partagé.
    global _CHROMA_CLIENT

    if _CHROMA_CLIENT is None:
        _CHROMA_CLIENT = get_shared_chroma_client()

    cached_collection = _CHROMA_COLLECTIONS.get(collection_name)
    if cached_collection is not None:
        return _CHROMA_CLIENT, cached_collection

    collection = _CHROMA_CLIENT.get_or_create_collection(name=collection_name)
    _CHROMA_COLLECTIONS[collection_name] = collection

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
    Retourne la collection ChromaDB des CV.

    - Si ``client`` est fourni, la collection est résolue dessus.
    - Sinon, le client singleton global est utilisé.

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

    Retourne ``-1`` si l'accès à la collection échoue.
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
    Réinitialise le singleton client ChromaDB sans fermeture définitive.

    Utile pour les tests ou le rechargement : le client sera recréé au
    prochain appel.
    """
    global _CHROMA_CLIENT
    if _CHROMA_CLIENT is not None:
        try:
            clear = getattr(_CHROMA_CLIENT, "clear_system_cache", None)
            if callable(clear):
                clear()
        except Exception:
            pass
    _CHROMA_CLIENT = None
    _CHROMA_COLLECTIONS.clear()
    logger.info("Singleton client ChromaDB réinitialisé.")
