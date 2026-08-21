"""
Point d'entrée de l'API REST pour la consultation des données (MongoDB via
Motor) et le pipeline de Sourcing & Matching sémantique.

``app`` (FastAPI) est défini ici : la commande `uvicorn entrypoints.api:app`
(port 8000, docker-compose) charge ce paquet et son attribut ``app``.

Les routeurs sont isolés par responsabilité :
  - ``routers/candidates.py``  → GET /candidats, /candidats/{id}, /evaluations
  - ``routers/reports.py``     → GET /reports/candidat/{id}, POST /reports/{id}/decision
  - ``routers/sourcing.py``    → POST /sourcing/process-cv, POST /sourcing/match

Les modèles Pydantic (``models.py``) et les sérialiseurs (``serializers.py``)
sont également isolés par responsabilité.
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from entrypoints.api.routers import candidates, reports, sourcing

logger = logging.getLogger("smartrecrut-ai-api")


# ---------------- Lifespan ----------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Gestion du cycle de vie de l'application.

    - Création des index MongoDB au démarrage, avec retries.
    """
    max_retries = 5
    retry_delay = 3

    for i in range(max_retries):
        try:
            logger.info(
                "Tentative de connexion MongoDB et création des index (%d/%d)...",
                i + 1,
                max_retries,
            )
            from app.config.database import create_indexes

            await create_indexes()
            logger.info("MongoDB prêt et index vérifiés.")
            break
        except Exception as e:
            if i == max_retries - 1:
                logger.error("Échec critique après %d tentatives : %s", max_retries, e)
                raise
            logger.warning(
                "MongoDB pas encore prêt : %s. Nouvelle tentative dans %ds...",
                e,
                retry_delay,
            )
            await asyncio.sleep(retry_delay)

    yield
    try:
        from app.config.database import close_db

        await close_db()
    except Exception as e:
        logger.warning("Fermeture MongoDB échouée (non bloquant) : %s", str(e))


app = FastAPI(
    title="SmartRecrut AI API",
    description="API for managing SmartRecrut AI candidates, evaluations, and semantic matching (MongoDB).",
    version="2.1.0",
    lifespan=lifespan,
)

# CORS — autorise le frontend React sur localhost:5173.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Assemblage des routeurs spécialisés.
app.include_router(candidates.router)
app.include_router(reports.router)
app.include_router(sourcing.router)


__all__ = ["app"]
