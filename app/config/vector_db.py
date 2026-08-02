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
# CRITIQUE — "ChromaDB se déconnecte" :
#   ChromaDB en mode PersistentClient stocke ses données dans une base
#   SQLite (chroma.sqlite3). Ouvrir PLUSIEURS PersistentClient sur le
#   MÊME répertoire (même processus, ou processus concurrents) provoque
#   des verrous SQLite intermittents ("database is locked"), des fuites
#   de handlers et des échecs qui ressemblent à des déconnexions.
#
#   Avant ce correctif, GET /system/status créait UN NOUVEAU client à
#   chaque poll (toutes les 5s) et app/config/context.py en créait un
#   second dans le worker. On garantit désormais :
#     1. Un seul client par processus (singleton strict).
#     2. Les collections sont résolues UNE SEULE fois puis mises en cache.
#     3. Le check de statut réutilise le singleton (chroma_heartbeat).
#     4. Fermeture propre au shutdown (close_chroma_client).
# ────────────────────────────────────────────────────────────────────────
_CHROMA_CLIENT: Optional[ClientAPI] = None
_CHROMA_COLLECTIONS: dict[str, Collection] = {}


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

    AVERTISSEMENT : ne pas appeler cette fonction à la légère.
    Préférer get_shared_chroma_client() / get_chroma_client_and_collection()
    qui réutilisent le singleton du processus. Créer des clients en boucle
    sur le même répertoire persistant provoque des verrous SQLite.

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


def get_shared_chroma_client() -> ClientAPI:
    """
    Retourne le client ChromaDB SINGLETON du processus (le crée une fois).

    C'est le seul chemin recommandé pour obtenir le client : il garantit
    qu'il n'existe qu'UN SEUL PersistentClient par processus, ce qui évite
    les verrous SQLite et les "déconnexions" ChromaDB.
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

    Utilisé par GET /system/status (poll toutes les 5s). Avant, chaque poll
    créait un NOUVEAU PersistentClient sur le même dossier, ce qui verrouillait
    le SQLite sous-jacent et donnait l'impression que ChromaDB "se déconnectait".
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
    Ferme proprement le client singleton (à appeler UNIQUEMENT au shutdown).

    Après cet appel, le module redevient réinitialisable (lazy) : le prochain
    appel à get_shared_chroma_client() créera un nouveau client.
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
    Fonction UNIQUE pour obtenir le client ET la collection ChromaDB.

    Garanties :
    - Le **client** est un singleton (partagé globalement) pour éviter les
      problèmes de cache mémoire ChromaDB.
    - La **collection** est résolue UNE SEULE FOIS puis mise en cache :
      on évite un get_or_create_collection() à chaque appel (coût + risque
      de verrou sur le catalogue SQLite).

    Retourne (client, collection) — les deux garantis non-None.
    """
    if client is not None:
        # Mode explicite — l'appelant fournit son propre client
        col = client.get_or_create_collection(name=collection_name)
        return client, col

    # Mode singleton — seul le client est partagé
    global _CHROMA_CLIENT

    if _CHROMA_CLIENT is None:
        _CHROMA_CLIENT = get_shared_chroma_client()

    # Collection mise en cache : un seul get_or_create par nom de collection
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

    Utilise le même nettoyage que close_chroma_client() mais sans fermer
    définitivement : le client est simplement libéré et sera recréé au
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
