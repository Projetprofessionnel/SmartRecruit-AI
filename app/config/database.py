"""
Configuration MongoDB via Motor (driver asynchrone officiel).

Fournit :
- Un client Motor global initialisé au démarrage (SINGLETON strict).
- Une fonction asynchrone get_db() pour l'injection dans FastAPI et les agents.
- La création automatique des index essentiels (email unique, date_entretien).

IMPORTANT — Pool de connexions :
  Par défaut, AsyncIOMotorClient crée un pool de 100 connexions (maxPoolSize=100).
  Cela provoque "énormément de connexions MongoDB ouvertes/fermées en boucle"
  dans chaque processus. On configure explicitement maxPoolSize=1 (connexion unique)
  et minPoolSize=0 (pas de connexion idle persistante en dehors des opérations).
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
_db_name = "recrutement"
if "//" in MONGODB_URI:
    path_part = MONGODB_URI.rsplit("/", 1)[-1]
    _db_name = path_part.split("?")[0] or _db_name

# ── Singleton du client Motor ─────────────────────────────────────
# CRITIQUE : ne JAMAIS réassigner _client à None après initialisation.
# Le pool de connexions est limité à 1 pour éviter la multiplication
# des connexions MongoDB. maxPoolSize=1 signifie qu'une seule connexion
# est conservée et réutilisée pour toutes les opérations.
# ──────────────────────────────────────────────────────────────────
_client: AsyncIOMotorClient | None = None
_db: AsyncIOMotorDatabase | None = None


def get_motor_client() -> AsyncIOMotorClient:
    """Retourne le client Motor global (le crée UNE SEULE fois au premier appel)."""
    global _client
    if _client is None:
        # TLS activé uniquement pour les connexions distantes (Atlas / mongodb+srv)
        use_tls = MONGODB_URI.startswith("mongodb+srv://") or "tls=true" in MONGODB_URI

        kwargs: dict = {
            # Pool réduit à 1 connexion pour éviter la multiplication des connexions
            "maxPoolSize": 1,
            "minPoolSize": 0,
            # Timeouts pour éviter les connexions fantômes
            "serverSelectionTimeoutMS": 5000,
            "connectTimeoutMS": 5000,
            "socketTimeoutMS": 30000,
            # Heartbeat toutes les 30s (vs 10s par défaut) pour réduire le trafic
            "heartbeatFrequencyMS": 30000,
        }

        if use_tls:
            import certifi
            kwargs.update(tls=True, tlsCAFile=certifi.where())

        _client = AsyncIOMotorClient(MONGODB_URI, **kwargs)
        logger.info(
            "Motor client created for MongoDB (pool=1, TLS=%s).", use_tls,
        )
    return _client


def get_database() -> AsyncIOMotorDatabase:
    """Retourne l'instance de base de données (SINGLETON, créée une seule fois)."""
    global _db
    if _db is None:
        client = get_motor_client()
        _db = client[_db_name]
        logger.debug("Motor database instance acquired: %s", _db_name)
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
    Ferme proprement le client Motor (à appeler UNE SEULE fois au shutdown).

    NOTE : après cet appel, le module redevient réinitialisable (lazy).
    En production normale (pas de test), close_db ne devrait être appelée
    qu'au shutdown global de l'application, pas entre chaque requête.
    """
    global _client, _db
    if _client is not None:
        _client.close()
        _client = None
        _db = None
        logger.info("Motor client closed.")
