"""
Configuration MongoDB via Motor (driver asynchrone officiel).

Fournit :
- Un client Motor global initialisé au démarrage.
- Une fonction asynchrone get_db() pour l'injection dans FastAPI et les agents.
- La création automatique des index essentiels (email unique, date_entretien).
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import AsyncGenerator

from dotenv import load_dotenv
from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase

logger = logging.getLogger("smartrecrut-ai-agent")

# Charge automatiquement le fichier .env à la racine du projet
_env_path = Path(__file__).resolve().parent.parent.parent / ".env"
if _env_path.exists():
    load_dotenv(dotenv_path=_env_path)
    logger.info("Fichier .env chargé depuis : %s", _env_path)

MONGODB_URI = os.getenv("MONGODB_URI", "mongodb://root:example@mongodb:27017/recrutement?authSource=admin")

# Le nom de la base est extrait de l'URI (dernier segment avant ?), ou "recrutement" par défaut.
# Exemple : mongodb://.../recrutement?authSource=admin -> recrutement
_db_name = "recrutement"
if "//" in MONGODB_URI:
    path_part = MONGODB_URI.rsplit("/", 1)[-1]
    _db_name = path_part.split("?")[0] or _db_name

_client: AsyncIOMotorClient | None = None
_db: AsyncIOMotorDatabase | None = None


def get_motor_client() -> AsyncIOMotorClient:
    """Retourne le client Motor global (le crée si nécessaire)."""
    global _client
    if _client is None:
        _client = AsyncIOMotorClient(MONGODB_URI)
        logger.info("Motor client created for MongoDB.")
    return _client


def get_database() -> AsyncIOMotorDatabase:
    """Retourne l'instance de base de données (la crée si nécessaire)."""
    global _db
    if _db is None:
        client = get_motor_client()
        _db = client[_db_name]
        logger.info("Motor database instance acquired: %s", _db_name)
    return _db


async def get_db() -> AsyncGenerator[AsyncIOMotorDatabase, None]:
    """
    Dépendance FastAPI / injection asynchrone pour obtenir l'instance MongoDB.

    Usage dans un endpoint :
        @app.get("/candidats")
        async def list_candidats(db = Depends(get_db)):
            ...
    """
    yield get_database()


async def create_indexes() -> None:
    """
    Crée les index essentiels au démarrage de l'application.

    Appelé depuis le lifespan de l'API FastAPI ou explicitement avant le worker.
    Ne lève pas d'exception en cas d'échec pour ne pas casser le démarrage.
    """
    db = get_database()
    try:
        # Index unique sur email dans la collection candidats
        await db.candidats.create_index("email", unique=True, name="idx_candidats_email_unique")
        logger.info("Index unique créé/vérifié : candidats.email")
    except Exception as e:
        logger.error("Échec création index candidats.email : %s", str(e))

    try:
        # Index sur date_entretien pour le tri rapide des évaluations
        await db.candidats.create_index(
            "evaluations.date_entretien", name="idx_evaluations_date_entretien"
        )
        logger.info("Index créé/vérifié : candidats.evaluations.date_entretien")
    except Exception as e:
        logger.error("Échec création index evaluations.date_entretien : %s", str(e))


async def close_db() -> None:
    """Ferme proprement le client Motor (à appeler au shutdown)."""
    global _client, _db
    if _client is not None:
        _client.close()
        _client = None
        _db = None
        logger.info("Motor client closed.")
