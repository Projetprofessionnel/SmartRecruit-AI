"""
Point d'entrée API REST pour le pipeline d'orchestration LangGraph.

L'application FastAPI assemble les routeurs spécialisés :
  - ``/orchestrator``     → pipeline SSE, mono-CV, évaluations (routers/orchestrator.py)
  - ``/system``           → état du système et scan des données (routers/system.py)
  - ``/reports``          → rapports JSON/PDF (routers/reports.py)
  - ``/candidats``        → liste du dashboard (routers/candidates.py)
  - ``/interview``        → validation du token et fin d'entretien (routers/interviews.py)

Les modèles Pydantic (app/api/models.py), l'état global du pipeline
(app/api/state.py) et les vérifications de connectivité (app/api/checks.py)
sont également isolés par responsabilité.
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routers import (
    candidates,
    interviews,
    orchestrator,
    reports,
    system,
)
from app.config.auto_scan import scan_data_directories
from app.config.database import close_db, create_indexes

logger = logging.getLogger("smartrecrut-api")


# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------

async def _ensure_rag_benchmarks_ready() -> None:
    """Indexe la base de connaissances RAG (eval_benchmarks) au démarrage."""
    try:
        from app.services.eval_rag_service import ensure_benchmarks_indexed

        indexed = ensure_benchmarks_indexed()
        if indexed:
            logger.info("Base de connaissances RAG indexée (eval_benchmarks).")
        else:
            logger.error(
                "Indexation des benchmarks RAG impossible au démarrage. "
                "Le Few-Shot sera indisponible."
            )
    except Exception as e:
        logger.error("Échec indexation benchmarks au démarrage: %s", str(e)[:200])


async def _purge_orphan_evaluations() -> None:
    """
    Purge des évaluations orphelines bloquées en ``in_progress``.

    Un statut ``evaluation_status="in_progress"`` laissé par une tâche
    interrompue empêcherait tout redéclenchement de l'évaluation. Ces états
    sont nettoyés au démarrage afin qu'un candidat bloqué puisse être
    ré-évalué normalement après redémarrage.
    """
    try:
        from app.config.database import get_database

        db = get_database()
        purge = await db.candidats.update_many(
            {"evaluation_status": "in_progress"},
            {"$unset": {"evaluation_status": ""}},
        )
        if purge.modified_count > 0:
            logger.warning(
                "Nettoyage au démarrage : %d candidat(s) avaient evaluation_status "
                "bloqué 'in_progress' (orphelins) — statut purgé, ré-évaluation possible.",
                purge.modified_count,
            )
        else:
            logger.debug("Aucune évaluation orpheline 'in_progress' à purger.")
    except Exception as purge_err:
        logger.warning(
            "Nettoyage des évaluations orphelines impossible (non bloquant) : %s",
            str(purge_err)[:200],
        )


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Initialise MongoDB, le scan des données et le RAG au démarrage."""
    logger.info("=== Démarrage SmartRecrut Orchestrator API ===")

    max_retries = 5
    retry_delay = 3
    for i in range(max_retries):
        try:
            await create_indexes()
            logger.info("MongoDB prêt et index vérifiés.")
            break
        except Exception as e:
            if i == max_retries - 1:
                logger.warning("MongoDB non disponible après %d tentatives : %s", max_retries, e)
            else:
                logger.warning("MongoDB pas encore prêt (%s), nouvelle tentative dans %ds…", e, retry_delay)
                await asyncio.sleep(retry_delay)

    scan_result = scan_data_directories()
    logger.info(
        "Scan automatique terminé : %d CV(s), %d fiche(s) de poste",
        scan_result.cv_count, scan_result.jd_count,
    )

    await _ensure_rag_benchmarks_ready()
    await _purge_orphan_evaluations()

    yield
    await close_db()
    logger.info("=== Arrêt SmartRecrut Orchestrator API ===")


# ---------------------------------------------------------------------------
# Application FastAPI
# ---------------------------------------------------------------------------

app = FastAPI(
    title="SmartRecrut Orchestrator API",
    description="Pipeline multi-agents LangGraph : Sourcing → Matching → Entretien LiveKit → Évaluation",
    version="2.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Assemblage des routeurs spécialisés.
app.include_router(system.router)
app.include_router(orchestrator.router)
app.include_router(reports.router)
app.include_router(candidates.router)
app.include_router(interviews.router)


if __name__ == "__main__":
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    uvicorn.run("app.api.main:app", host="0.0.0.0", port=8081, reload=False, log_level="info")
