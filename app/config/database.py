"""
Configuration et accès MongoDB via Motor (driver asynchrone officiel).

Ce module fournit :
- un client Motor global unique (singleton strict) par processus ;
- la fonction asynchrone ``get_db()`` utilisée pour l'injection FastAPI ;
- la création des index essentiels au démarrage.

Le pool de connexions est volontairement réduit à une connexion unique
(``maxPoolSize=1``) afin d'éviter la multiplication des connexions MongoDB
ouvertes et fermées en boucle dans chaque processus.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import AsyncGenerator

from dotenv import load_dotenv
from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase

logger = logging.getLogger("smartrecrut-ai-agent")

# Charge le fichier .env situé à la racine du projet.
_ENV_PATH = Path(__file__).resolve().parent.parent.parent / ".env"
if _ENV_PATH.exists():
    load_dotenv(dotenv_path=_ENV_PATH)
    logger.info("Fichier .env chargé depuis : %s", _ENV_PATH)

MONGODB_URI = os.getenv(
    "MONGODB_URI",
    "mongodb://root:example@mongodb:27017/recrutement?authSource=admin",
)

# Le nom de la base est extrait de l'URI (dernier segment avant "?"),
# ou "recrutement" par défaut.
_db_name = "recrutement"
if "//" in MONGODB_URI:
    path_part = MONGODB_URI.rsplit("/", 1)[-1]
    _db_name = path_part.split("?")[0] or _db_name

# Singleton du client Motor et de la base de données.
_client: AsyncIOMotorClient | None = None
_db: AsyncIOMotorDatabase | None = None


def get_motor_client() -> AsyncIOMotorClient:
    """Retourne le client Motor global, créé une seule fois au premier appel."""
    global _client
    if _client is None:
        # TLS activé uniquement pour les connexions distantes (Atlas / mongodb+srv).
        use_tls = MONGODB_URI.startswith("mongodb+srv://") or "tls=true" in MONGODB_URI

        kwargs: dict = {
            "maxPoolSize": 1,
            "minPoolSize": 0,
            "serverSelectionTimeoutMS": 5000,
            "connectTimeoutMS": 5000,
            "socketTimeoutMS": 30000,
            "heartbeatFrequencyMS": 30000,
        }

        if use_tls:
            import certifi
            kwargs.update(tls=True, tlsCAFile=certifi.where())

        _client = AsyncIOMotorClient(MONGODB_URI, **kwargs)
        logger.info("Motor client created for MongoDB (pool=1, TLS=%s).", use_tls)
    return _client


def get_database() -> AsyncIOMotorDatabase:
    """Retourne l'instance de base de données (singleton, créée une seule fois)."""
    global _db
    if _db is None:
        client = get_motor_client()
        _db = client[_db_name]
        logger.debug("Motor database instance acquired: %s", _db_name)
    return _db


async def get_db() -> AsyncGenerator[AsyncIOMotorDatabase, None]:
    """
    Dépendance FastAPI fournissant l'instance MongoDB.

    Usage dans un endpoint :

        @app.get("/candidats")
        async def list_candidats(db = Depends(get_db)): ...
    """
    yield get_database()


async def create_indexes() -> None:
    """
    Crée les index essentiels au démarrage de l'application.

    Un échec de création n'interrompt pas le démarrage : l'erreur est
    loggée et le serveur continue.
    """
    db = get_database()
    try:
        await db.candidats.create_index("email", unique=True, name="idx_candidats_email_unique")
        logger.info("Index unique créé/vérifié : candidats.email")
    except Exception as e:
        logger.error("Échec création index candidats.email : %s", str(e))

    try:
        await db.candidats.create_index(
            "evaluations.date_entretien", name="idx_evaluations_date_entretien",
        )
        logger.info("Index créé/vérifié : candidats.evaluations.date_entretien")
    except Exception as e:
        logger.error("Échec création index evaluations.date_entretien : %s", str(e))


async def close_db() -> None:
    """
    Ferme proprement le client Motor.

    À appeler une seule fois au shutdown global de l'application.
    Après cet appel, le module redevient réinitialisable (lazy).
    """
    global _client, _db
    if _client is not None:
        _client.close()
        _client = None
        _db = None
        logger.info("Motor client closed.")
