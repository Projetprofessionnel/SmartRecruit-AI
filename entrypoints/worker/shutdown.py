"""
Teardown du shutdown du worker LiveKit Agent (Vocal).

Extrait de l'ancien ``entrypoints/worker.py`` : la notification de
l'évaluation à l'API Orchestrator (fire-and-forget HTTP) et la sauvegarde
finale de la mémoire Redis avec nettoyage du lock sont isolées ici.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import urllib.request
from typing import Any

from entrypoints.worker.config import resolve_candidat_doc

logger = logging.getLogger("SmartRecruitAI")


def notify_evaluate_background(candidat_id: str, transcription: str) -> None:
    """
    Déclenche l'évaluation RAG Few-Shot sur l'API Orchestrator (fire-and-forget).

    L'évaluation est LOURDE (modèle sentence-transformers, ChromaDB, N appels
    LLM séquentiels) : elle ne doit JAMAIS s'exécuter dans le cycle de vie de
    la room LiveKit (entrée sortante ou shutdown). On envoie simplement la
    transcription par HTTP (fire-and-forget) ; l'API la traite en tâche de
    fond, dans un processus qui survit au teardown du job LiveKit.
    """
    orchestrator_url = os.getenv("ORCHESTRATOR_URL", "http://localhost:8081").rstrip("/")
    url = f"{orchestrator_url}/orchestrator/evaluate-background"

    payload = json.dumps({
        "candidat_id": candidat_id,
        "transcription": transcription,
    }).encode("utf-8")

    request = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    def _post() -> None:
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                body = response.read().decode("utf-8", errors="replace")
                logger.info(
                    "SHUTDOWN: Notification évaluation envoyée à l'orchestrator "
                    "(candidat=%s, HTTP %s, réponse=%.120s)",
                    candidat_id, response.status, body,
                )
        except Exception as e:
            logger.error(
                "SHUTDOWN: Échec notification évaluation orchestrator pour %s: %s",
                candidat_id, str(e),
            )

    # Thread dédié : le POST est rapide (l'API répond immédiatement, l'évaluation
    # tourne en tâche de fond côté API) et ne bloque jamais le shutdown LiveKit.
    threading.Thread(
        target=_post,
        name=f"eval-notify-{candidat_id[:8]}",
        daemon=True,
    ).start()


def _build_transcript_text(messages: list[Any]) -> str:
    """Convertit les messages mémoire en transcription "ROLE: contenu"."""
    return "\n".join(
        f"{m.get('role', '?').upper()}: {m.get('content', '')}"
        for m in messages
        if m.get("content")
    )


async def shutdown_agent(ctx: Any) -> None:
    """
    Sauvegarde finale de la memoire Redis, déclenche l'évaluation NLP/ML
    sur la transcription complète, puis nettoie le lock.
    """
    try:
        candidat_id = ctx.proc.userdata.get("candidat_id")
        mem_data = ctx.proc.userdata.get("interview_memory")
        mem_repo = ctx.proc.userdata.get("interview_memory_repo")

        if mem_data is not None and mem_repo is not None:
            try:
                await mem_repo.save(mem_data)
                logger.info(
                    "SHUTDOWN: Memoire sauvegardee (room=%s, %d messages)",
                    ctx.room.name,
                    len(mem_data.messages) if mem_data.messages else 0,
                )

                # ── Déclenchement de l'évaluation NLP/ML ────────────
                # Garde anti-double : si /interview/end a déjà déclenché
                # l'évaluation (evaluation_status="in_progress") ou si le
                # rapport existe déjà (EVALUATED/"done"), on ne relance pas.
                evaluation_already_handled = False
                candidat_oid_for_notification: Any = None
                if candidat_id:
                    try:
                        candidat_doc = await resolve_candidat_doc(candidat_id)
                        if candidat_doc is not None:
                            # CORRECTIF : on retransmet l'ObjectId COMPLET du
                            # vrai candidat (str(_id)) dans la notification
                            # d'évaluation, et non le préfixe hex du room_name.
                            # Le préfixe n'est fiable pour la résolution que si
                            # la base le retrouve ; l'ObjectId l'est toujours.
                            candidat_oid_for_notification = str(candidat_doc.get("_id") or candidat_id)
                            evaluation_already_handled = (
                                candidat_doc.get("decision_status") == "EVALUATED"
                                or candidat_doc.get("evaluation_status") in ("in_progress", "done")
                            )
                    except Exception as resolve_err:
                        logger.warning(
                            "SHUTDOWN: Résolution candidat %s échouée: %s",
                            candidat_id, str(resolve_err),
                        )

                # Identifiant à notifier : ObjectId complet si résolu, sinon préfixe.
                notify_candidat_id = candidat_oid_for_notification or candidat_id

                if evaluation_already_handled:
                    logger.info(
                        "SHUTDOWN: Évaluation déjà déclenchée pour %s — skip",
                        notify_candidat_id,
                    )
                elif notify_candidat_id and getattr(mem_data, "messages", None):
                    transcription_text = _build_transcript_text(mem_data.messages)
                    if transcription_text.strip():
                        # DÉCOUPLAGE (correctif rapidité) : on ne lance PAS
                        # l'évaluation lourde ici (RAG + embeddings + N appels
                        # LLM séquentiels) car elle s'exécuterait dans le cycle
                        # de vie de la room LiveKit et serait tuée au teardown
                        # du job. On notifie simplement l'API Orchestrator par
                        # HTTP (fire-and-forget, thread daemon).
                        logger.info(
                            "SHUTDOWN: Notification évaluation orchestrator pour %s (%d car.)",
                            notify_candidat_id,
                            len(transcription_text),
                        )
                        notify_evaluate_background(
                            candidat_id=notify_candidat_id,
                            transcription=transcription_text,
                        )

                # Fermeture propre du client memoire
                if hasattr(mem_repo, '_redis') and mem_repo._redis is not None:
                    await mem_repo._redis.aclose()
            except Exception as e:
                logger.error("SHUTDOWN: Echec sauvegarde memoire: %s", e)

        # Nettoyage du lock Redis (réutilise la connexion existante)
        lock_client = ctx.proc.userdata.get("redis_lock_client")
        if lock_client is not None:
            try:
                lock_key = f"agent_lock:{ctx.room.name}"
                await lock_client.delete(lock_key)
                logger.info("SHUTDOWN: Lock Redis supprime (%s)", lock_key)
                await lock_client.aclose()
            except Exception as e:
                logger.warning("SHUTDOWN: Echec nettoyage lock: %s", e)

    except Exception:
        logger.exception("SHUTDOWN: Erreur lors du shutdown")
