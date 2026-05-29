from __future__ import annotations

import asyncio
import hashlib
import logging
import uuid
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import select, delete
from sqlalchemy.exc import SQLAlchemyError

from app.application.sourcing_matching.types import MatchedCandidateResult
from app.agents.matching_agent import match_cv_with_jd, upsert_cv_embedding
from app.agents.sourcing_agent import extract_structured_cv_from_text
from app.infrastructure.database.models.candidat import Candidat
from app.infrastructure.database.models.evaluation import Evaluation  # noqa: F401 (keep for future)
from app.infrastructure.database.models.shortlist import Shortlist
from app.infrastructure.database.session import get_session

logger = logging.getLogger("recruteur-agent")


def _stable_jd_key(jd_text: str) -> str:
    raw = (jd_text or "").strip().encode("utf-8", errors="replace")
    return hashlib.sha256(raw).hexdigest()


async def run_sourcing_and_semantic_matching_pipeline(
    *,
    cv_text: str,
    jd_text: str,
    candidate_cv_url: Optional[str] = None,
    top_k: int = 5,
    room_name: Optional[str] = None,
) -> list[MatchedCandidateResult]:
    """
    Pipeline autonome (à exécuter avant LiveKit) :

    1) Structure CV (compétences, expérience, diplômes, nom, email)
    2) Upsert embedding CV dans ChromaDB
    3) Match JD vs embeddings ChromaDB => meilleurs CV
    4) Persiste dans PostgreSQL.shortlists (jd_key, candidat_id, score_cosinus, etc.)

    Retourne la liste triée des candidats shortlistés.
    """
    # Yield pour ne pas bloquer l’event loop.
    await asyncio.sleep(0)

    if not cv_text or not cv_text.strip():
        raise ValueError("cv_text is required")
    if not jd_text or not jd_text.strip():
        raise ValueError("jd_text is required")

    structured = await extract_structured_cv_from_text(cv_text=cv_text)

    nom = structured.nom or (room_name or "Candidat")
    email = structured.email or (f"unknown-{uuid.uuid4().hex[:10]}@local.invalid")
    competences = structured.competences  # noqa: F841 (future usage)
    experience_years = structured.experience_years  # noqa: F841 (future usage)
    diplomes = structured.diplomes  # noqa: F841 (future usage)

    # jd_key stable (pour éviter de recréer à l’infini la shortlist pour la même JD)
    jd_key = _stable_jd_key(jd_text)

    # 1) Persist candidat (si pas déjà en DB) + upsert cv embedding
    async with get_session() as session:
        candidat: Optional[Candidat] = None

        try:
            # Note: init.sql ne garantit pas UNIQUE(email).
            result = await session.execute(select(Candidat).where(Candidat.email == email).limit(1))
            candidat = result.scalar_one_or_none()

            if candidat is None:
                candidat = Candidat(
                    nom=nom,
                    email=email,
                    telephone=None,
                    cv_url=candidate_cv_url,
                    created_at=datetime.now(timezone.utc),
                )
                session.add(candidat)
                await session.flush()  # candidat.id
            else:
                # Si cv_url fourni et champ vide => on complète
                if candidate_cv_url and not candidat.cv_url:
                    candidat.cv_url = candidate_cv_url
                    await session.flush()
        except SQLAlchemyError as e:
            logger.error("DB candidate upsert failed: %s", str(e))
            raise

        # Assigner un id Chroma stable = candidat.id
        try:
            _ = await upsert_cv_embedding(
                cv_text=cv_text,
                nom=nom,
                email=email,
                cv_url=candidate_cv_url,
                candidat_id=candidat.id,
                client=None,
            )
        except Exception as e:
            logger.error("Chroma upsert CV failed: %s", str(e))
            raise

        # 2) Matching Chroma <- JD
        matches = await match_cv_with_jd(jd_text=jd_text, top_k=top_k, client=None)

        # 3) Persist shortlists
        shortlist_rows: list[Shortlist] = []
        for m in matches:
            # candidat_id = chroma_id (nous avons upsert avec candidat.id)
            # donc c'est un UUID string.
            try:
                candidat_uuid = uuid.UUID(str(m.candidat_id))
            except Exception:
                continue

            shortlist_rows.append(
                Shortlist(
                    jd_key=jd_key,
                    candidat_id=candidat_uuid,
                    score_cosinus=float(m.score_cosinus),
                    nom_candidat=m.nom,
                    email_candidat=m.email,
                    cv_url=m.cv_url or candidate_cv_url,
                )
            )

        # NOTE:
        # init.sql n’impose pas d’unicité (jd_key, candidat_id). On peut créer des doublons.
        # Pour rester autonome sans migrations complexes, on supprime au préalable si on veut.
        # Ici: on supprime la shortlist existante pour jd_key.
        try:
            await session.execute(delete(Shortlist).where(Shortlist.jd_key == jd_key))
            session.add_all(shortlist_rows)
            await session.commit()
        except SQLAlchemyError as e:
            logger.error("DB shortlists persist failed: %s", str(e))
            await session.rollback()
            raise

    # Conversion du résultat en type applicatif
    return [
        MatchedCandidateResult(
            candidat_id=m.candidat_id,
            nom=m.nom,
            email=m.email,
            cv_url=m.cv_url,
            score_cosinus=m.score_cosinus,
        )
        for m in matches
    ]
