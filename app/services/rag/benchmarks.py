"""
Chargement et indexation des benchmarks RAG Few-Shot.

Extrait de l'ancien ``app/services/eval_rag_service.py`` : lecture du fichier
``eval_benchmarks.json``, validation des cas, indexation par lots dans
ChromaDB et purge/ré-indexation quand la source change (hash SHA-256).
"""

from __future__ import annotations

import hashlib
import json
import logging
from typing import Any, Optional

from app.config.vector_db import get_chroma_client_and_collection
from app.services.rag.constants import (
    BENCHMARK_COLLECTION_NAME,
    BENCHMARK_FILE,
    BENCHMARK_HASH_META_KEY,
    CHROMA_BATCH_SIZE,
    LEGACY_SCORE_KEYS,
    SCORE_KEYS,
)
from app.services.rag.embeddings import build_embedding

logger = logging.getLogger("smartrecrut-ai-agent")


def _safe_str(val: Any, default: str = "") -> str:
    """Extrait une chaîne depuis une valeur metadata ChromaDB."""
    if isinstance(val, str):
        return val
    if val is not None:
        return str(val)
    return default


def _safe_float(val: Any, default: float = 0.0) -> float:
    """Extrait un float depuis une valeur metadata ChromaDB."""
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        try:
            return float(val)
        except (ValueError, TypeError):
            pass
    return default


def extract_benchmark_scores(scores: dict[str, Any]) -> dict[str, float]:
    """
    Normalise les scores d'un benchmark en clés canoniques ``score_*``.

    Supporte le format historique (``pertinence``, ``capacite_argumentation``)
    et le format alternatif (``score_pertinence``, ``score_argumentation``).
    """
    scores = scores or {}
    result: dict[str, float] = {}
    for canonical_key, legacy_key in zip(SCORE_KEYS, LEGACY_SCORE_KEYS):
        raw = scores.get(canonical_key, scores.get(legacy_key, 0.0))
        try:
            result[canonical_key] = float(raw)
        except (TypeError, ValueError):
            result[canonical_key] = 0.0
    return result


def _compute_benchmark_hash(benchmarks: list[dict[str, Any]]) -> str:
    """Hash SHA-256 stable du contenu source des benchmarks."""
    payload = json.dumps(
        benchmarks,
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _get_collection_benchmark_hash(collection) -> Optional[str]:
    """Lit le hash source stocké dans les métadonnées de la collection."""
    try:
        md = getattr(collection, "metadata", None)
        if isinstance(md, dict):
            value = md.get(BENCHMARK_HASH_META_KEY)
            if isinstance(value, str) and value:
                return value
    except Exception as e:
        logger.debug("Lecture hash collection échouée : %s", str(e))
    return None


def load_benchmarks_from_disk() -> list[dict[str, Any]]:
    """
    Charge le fichier JSON des scénarios validés.

    Returns:
        Liste des dictionnaires bruts, vide si fichier introuvable/invalide.
    """
    if not BENCHMARK_FILE.exists():
        logger.warning(
            "Fichier de benchmarks introuvable : %s. Le RAG Few-Shot sera indisponible.",
            BENCHMARK_FILE,
        )
        return []

    try:
        with open(BENCHMARK_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list) or len(data) == 0:
            logger.warning("Le fichier de benchmarks est vide ou mal formaté.")
            return []
        logger.info("Benchmarks chargés : %d cas depuis %s", len(data), BENCHMARK_FILE)
        return data
    except Exception as e:
        logger.error("Erreur de lecture du fichier de benchmarks : %s", str(e))
        return []


def index_benchmarks_in_chromadb(
    benchmarks: list[dict[str, Any]],
) -> int:
    """
    Indexe les cas étalonnés dans la collection ChromaDB 'eval_benchmarks'.

    Indexation versionnée : si la collection contient des données mais que le
    hash source diffère du fichier actuel, elle est purgée puis ré-indexée.
    Les insertions sont faites par lots (``CHROMA_BATCH_SIZE``) pour rester
    sous la limite de ChromaDB Cloud.

    Returns:
        Nombre d'éléments indexés (0 si déjà indexé ou échec).
    """
    if not benchmarks:
        return 0

    try:
        _, collection = get_chroma_client_and_collection(
            collection_name=BENCHMARK_COLLECTION_NAME,
        )
    except Exception as e:
        logger.error("Échec d'accès à la collection '%s' : %s", BENCHMARK_COLLECTION_NAME, str(e))
        return 0

    try:
        existing_count = collection.count()
    except Exception:
        existing_count = 0

    stored_hash = _get_collection_benchmark_hash(collection)
    new_hash = _compute_benchmark_hash(benchmarks)

    if existing_count > 0 and stored_hash != new_hash:
        logger.warning(
            "Collection '%s' : source des benchmarks modifiée ou non versionnée "
            "(stored_hash=%s) — purge et ré-indexation de %d documents.",
            BENCHMARK_COLLECTION_NAME,
            stored_hash or "None",
            existing_count,
        )
        try:
            collection.delete(where={})
        except Exception as e:
            logger.error("Échec de la purge de la collection '%s' : %s", BENCHMARK_COLLECTION_NAME, str(e))
            return 0
        existing_count = 0

    if existing_count > 0:
        logger.info(
            "Collection '%s' déjà indexée (%d documents, source à jour). Skip re-index.",
            BENCHMARK_COLLECTION_NAME, existing_count,
        )
        return 0

    ids: list[str] = []
    all_embeddings: list[list[float]] = []
    all_metadatas: list[dict[str, Any]] = []
    documents: list[str] = []

    for index, bench in enumerate(benchmarks):
        bench_id = _safe_str(bench.get("id")) or f"bench-{index}"
        question = _safe_str(bench.get("question")).strip()
        reference_answer = _safe_str(
            bench.get("reference_answer") or bench.get("reponse_candidat") or ""
        ).strip()
        justification = _safe_str(bench.get("justification"))
        scores = extract_benchmark_scores(bench.get("scores") or {})

        if not question or not reference_answer:
            logger.warning("Benchmark %s ignoré : question ou réponse manquante.", bench_id)
            continue

        # Texte à vectoriser : question + réponse (meilleure sémantique).
        combined_text = f"Recruteur : {question}\nCandidat :\n{reference_answer}"

        # Un échec d'embedding sur un scénario ne bloque pas les autres.
        try:
            embedding = build_embedding(combined_text)
        except Exception as embed_err:
            logger.error("Benchmark %s ignoré : échec génération embedding (%s).", bench_id, str(embed_err)[:200])
            continue

        ids.append(bench_id)
        all_embeddings.append(embedding.tolist())
        all_metadatas.append({
            "question": question,
            "reference_answer": reference_answer,
            **scores,
            "justification": justification,
        })
        documents.append(combined_text)

    if not ids:
        logger.warning("Aucun benchmark valide à indexer dans '%s'.", BENCHMARK_COLLECTION_NAME)
        return 0

    # Insertion par lots pour respecter la limite ChromaDB Cloud.
    batch_start: int = 0
    batch_size: int = max(1, CHROMA_BATCH_SIZE)
    total_inserted: int = 0
    try:
        for batch_start in range(0, len(ids), batch_size):
            batch_end = batch_start + batch_size
            collection.add(
                ids=ids[batch_start:batch_end],
                embeddings=all_embeddings[batch_start:batch_end],  # type: ignore[arg-type]
                metadatas=all_metadatas[batch_start:batch_end],  # type: ignore[arg-type]
                documents=documents[batch_start:batch_end],
            )
            total_inserted += batch_end - batch_start
            logger.info(
                "Lot %d/%d inséré : %d documents",
                batch_start // batch_size + 1,
                (len(ids) + batch_size - 1) // batch_size,
                batch_end - batch_start,
            )
    except Exception as e:
        total_batches = (len(ids) + batch_size - 1) // batch_size
        current_batch = batch_start // batch_size + 1
        logger.error(
            "Échec de l'indexation ChromaDB des benchmarks (lot %d/%d, "
            "insertion partielle=%d/%d) : %s",
            current_batch,
            total_batches,
            total_inserted,
            len(ids),
            str(e),
        )
        return total_inserted

    try:
        collection.modify(metadata={BENCHMARK_HASH_META_KEY: new_hash})
    except Exception as e:
        logger.warning(
            "Impossible de stocker le hash source dans la collection '%s' : %s",
            BENCHMARK_COLLECTION_NAME, str(e),
        )

    logger.info(
        "Indexation ChromaDB terminée : %d benchmarks dans '%s'.",
        len(ids), BENCHMARK_COLLECTION_NAME,
    )
    return len(ids)


def ensure_benchmarks_indexed() -> bool:
    """
    Garantit que les benchmarks sont chargés et indexés dans ChromaDB.

    À appeler au démarrage (prewarm) pour éviter la latence au premier appel
    d'évaluation.

    Returns:
        True si l'indexation a réussi ou était déjà présente, False sinon.
    """
    try:
        benchmarks = load_benchmarks_from_disk()
        if not benchmarks:
            return False
        index_benchmarks_in_chromadb(benchmarks)
        return True
    except Exception as e:
        logger.error("Échec de l'initialisation des benchmarks RAG : %s", str(e))
        return False
