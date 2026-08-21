"""
Routeurs REST de supervision du système (état et scan des données).

Extrait de ``app/api/main.py`` : les endpoints ``/system/status`` et
``/system/refresh-scan`` fournissent au dashboard frontend l'état des
bases de données et la progression des évaluations.
"""

from __future__ import annotations

import asyncio
import os
import logging

from fastapi import APIRouter

from app.api.checks import (
    _check_chroma,
    _check_mongo,
    _check_redis,
    _compute_evaluation_progress,
    _count_livekit_agents,
)
from app.api.models import SystemStatusResponse
from app.api.state import any_pipeline_running
from app.config.auto_scan import AutoScanResult, get_last_scan, scan_data_directories

logger = logging.getLogger("smartrecrut-api")

router = APIRouter(tags=["system"])


@router.get("/system/status", response_model=SystemStatusResponse)
async def system_status():
    """Renvoie l'état complet du système (bases, workers et progression)."""
    scan = get_last_scan() or AutoScanResult()

    # Checks exécutés en parallèle : la réponse attend au maximum
    # max(timeouts) ≈ 4s, jamais la somme des trois.
    mongo_ok, redis_ok, chroma_ok = await asyncio.gather(
        _check_mongo(),
        _check_redis(),
        _check_chroma(),
    )

    livekit_ok = (
        bool(os.getenv("LIVEKIT_URL"))
        and bool(os.getenv("LIVEKIT_API_KEY"))
        and bool(os.getenv("LIVEKIT_API_SECRET"))
    )
    workers_count = 0
    if livekit_ok:
        workers_count = await _count_livekit_agents()

    total_shortlisted, evaluated_count, interviews_completed, all_evaluated = (
        await _compute_evaluation_progress(mongo_ok)
    )

    all_ok = mongo_ok and redis_ok and chroma_ok and livekit_ok
    return SystemStatusResponse(
        status="ready" if all_ok else "degraded",
        cv_count=scan.cv_count,
        cv_files=scan.cv_names,
        jd_count=scan.jd_count,
        jd_files=scan.jd_names,
        mongodb_connected=mongo_ok,
        redis_connected=redis_ok,
        chromadb_connected=chroma_ok,
        livekit_connected=livekit_ok,
        workers_registered=workers_count,
        pipeline_running=await any_pipeline_running(),
        total_shortlisted=total_shortlisted,
        evaluated_count=evaluated_count,
        interviews_completed=interviews_completed,
        all_evaluated=all_evaluated,
    )


@router.post("/system/refresh-scan")
async def refresh_scan():
    """Relance le scan des dossiers data/ et renvoie le nouveau résultat."""
    result = scan_data_directories()
    return {
        "status": "ok",
        "cv_count": result.cv_count,
        "cv_files": result.cv_names,
        "jd_count": result.jd_count,
        "jd_files": result.jd_names,
    }
