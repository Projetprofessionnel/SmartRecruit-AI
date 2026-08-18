"""
Service RAG Few-Shot pour l'évaluation des entretiens.

Charge les cas étalonnés depuis data/benchmarks/eval_benchmarks.json,
les stocke dans une collection ChromaDB dédiée (eval_benchmarks),
et fournit une recherche sémantique pour le Few-Shot prompting.

Flux :
1. Au premier appel, charge le fichier JSON et upsert dans ChromaDB (si collection vide).
2. Pour chaque question du transcript, recherche les k cas les plus similaires
   au-dessus d'un seuil de similarité configurable (RAG_SIMILARITY_THRESHOLD, défaut 0.80).
3. Retourne les cas avec leurs scores pour injection dans le prompt LLM.
4. Ne bloque jamais : si aucun cas ne dépasse le seuil, le contexte RAG est vide
   et le LLM évalue sur ses connaissances générales.

Compatibilité des données :
- Le fichier JSON de benchmarks utilise les clés `reponse_candidat` et
  `scores.{pertinence, clarte, coherence, maitrise_technique, soft_skills,
  capacite_argumentation}`.
- Le code lit également le format alternatif `reference_answer` /
  `scores.score_*` pour rester compatible avec d'éventuelles évolutions.

Indexation versionnée :
- Un hash SHA-256 du contenu source est stocké dans les métadonnées de la
  collection. Si le fichier change, la collection est purgée et ré-indexée
  automatiquement (évite une corruption permanente de la base).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
from sentence_transformers import SentenceTransformer

from app.config.vector_db import get_chroma_client_and_collection

logger = logging.getLogger("smartrecrut-ai-agent")

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------

BENCHMARK_COLLECTION_NAME = "eval_benchmarks"
BENCHMARK_FILE = Path(__file__).resolve().parent.parent.parent / "data" / "benchmarks" / "eval_benchmarks.json"

# Nombre de cas étalonnés à retourner par question (env: RAG_TOP_K)
TOP_K = int(os.getenv("RAG_TOP_K", "3"))

# Seuil de similarité : seuls les cas >= seuil sont injectés dans le prompt.
# Si aucun cas n'atteint le seuil, le contexte RAG est vide (évaluation
# sur connaissances générales). Env: RAG_SIMILARITY_THRESHOLD
RAG_SIMILARITY_THRESHOLD = float(os.getenv("RAG_SIMILARITY_THRESHOLD", "0.80"))

# Nombre maximum de documents par appel collection.add().
# IMPORTANT (découvert en test) : ChromaDB Cloud (trychroma.com) limite chaque
# requête add()/upsert() à 300 enregistrements — une insertion de 380 documents
# en un seul appel échoue avec HTTP 422 "Quota exceeded: current usage of 380
# exceeds limit of 300". On insère donc par lots de 250 pour rester sous la
# limite tout en limitant le nombre de requêtes. Env: CHROMA_BATCH_SIZE
CHROMA_BATCH_SIZE = int(os.getenv("CHROMA_BATCH_SIZE", "250"))

_BENCHMARK_HASH_META_KEY = "benchmark_source_hash"

# Ordre canonique des 6 critères d'évaluation
SCORE_KEYS = (
    "score_pertinence",
    "score_clarte",
    "score_coherence",
    "score_maitrise_technique",
    "score_soft_skills",
    "score_argumentation",
)

# Clés historiques du fichier eval_benchmarks.json (mappées sur SCORE_KEYS)
LEGACY_SCORE_KEYS = (
    "pertinence",
    "clarte",
    "coherence",
    "maitrise_technique",
    "soft_skills",
    "capacite_argumentation",
)


# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------

@dataclass
class BenchmarkCase:
    """Un cas étalonné : question, référence, scores et justification."""

    id: str
    question: str
    reference_answer: str
    scores: dict[str, float]
    justification: str
    distance: float = 0.0  # distance ChromaDB (L2 sur vecteurs normalisés)
    similarity: float = 0.0  # similarité cosinus dérivée [−1, 1]

    def to_few_shot_example(self) -> str:
        """Formatte le cas comme un exemple Few-Shot pour le prompt LLM."""
        lines = [
            f"--- CAS ÉTALONNÉ : {self.id} ---",
            f"Question : {self.question}",
            f"Réponse de référence : {self.reference_answer}",
            "Scores attribués :",
            f"  - Pertinence : {self.scores.get('score_pertinence', 0.0):.1f}/10",
            f"  - Clarté : {self.scores.get('score_clarte', 0.0):.1f}/10",
            f"  - Cohérence : {self.scores.get('score_coherence', 0.0):.1f}/10",
            f"  - Maîtrise Technique : {self.scores.get('score_maitrise_technique', 0.0):.1f}/10",
            f"  - Soft Skills : {self.scores.get('score_soft_skills', 0.0):.1f}/10",
            f"  - Argumentation : {self.scores.get('score_argumentation', 0.0):.1f}/10",
            f"Justification : {self.justification}",
            "--- FIN DU CAS ÉTALONNÉ ---",
        ]
        return "\n".join(lines)


@dataclass
class RagContext:
    """Contexte RAG pour une question donnée : les cas les plus similaires."""

    question: str
    similar_cases: list[BenchmarkCase] = field(default_factory=list)

    def to_few_shot_prompt_block(self) -> str:
        """Génère le bloc Few-Shot à injecter dans le prompt du LLM."""
        if not self.similar_cases:
            return ""

        parts = [
            "Voici les cas étalonnés les plus proches de cette question :",
            "",
        ]
        for case in self.similar_cases:
            parts.append(case.to_few_shot_example())
            parts.append("")

        parts.extend([
            "Consigne : Évalue la réponse du candidat en te basant sur ces références.",
            "Compare la qualité, la pertinence et la structure de sa réponse aux cas étalonnés ci-dessus.",
            "Les scores doivent être cohérents avec les écarts observés par rapport aux références.",
        ])

        return "\n".join(parts)


# ---------------------------------------------------------------------------
# Lazy singleton model (réutilise le même que app/config/context.py)
# ---------------------------------------------------------------------------

_MODEL: Optional[SentenceTransformer] = None


def _get_model() -> SentenceTransformer:
    global _MODEL
    if _MODEL is None:
        try:
            # Réutilise le singleton préchargé par app/config/context.py
            # (même modèle all-MiniLM-L6-v2) pour éviter une double instance.
            from app.config.context import preload_embeddings_model
            _MODEL = preload_embeddings_model()
        except Exception:
            logger.info("Loading sentence-transformers model for RAG: all-MiniLM-L6-v2")
            _MODEL = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    return _MODEL


def _ensure_numpy_vector(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    if v.ndim != 1:
        v = v.reshape(-1)
    return v


def _build_embedding(text: str) -> np.ndarray:
    """
    Génère l'embedding d'un texte.

    Les vecteurs sont NORMALISÉS (norme 1) : avec l'espace L2 par défaut de
    ChromaDB, la distance retournée peut alors être convertie en similarité
    cosinus exacte via `_distance_to_similarity`.
    """
    model = _get_model()
    vec = model.encode([text], normalize_embeddings=True, convert_to_numpy=True)[0]
    return _ensure_numpy_vector(vec)


def _distance_to_similarity(distance: float) -> float:
    """
    Convertit une distance L2 ChromaDB en similarité cosinus.

    Pour des vecteurs unitaires (normalisés) : ||u − v||² = 2 − 2·cos(u, v)
    donc cos(u, v) = 1 − d²/2.
    """
    similarity = 1.0 - (float(distance) ** 2) / 2.0
    return max(-1.0, min(1.0, similarity))


# ---------------------------------------------------------------------------
# Helper : extraction sécurisée des metadata ChromaDB
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Normalisation des benchmarks (formats de clés multiples)
# ---------------------------------------------------------------------------

def _extract_benchmark_scores(scores: dict[str, Any]) -> dict[str, float]:
    """
    Normalise les scores d'un benchmark en clés canoniques `score_*`.

    Supporte :
      - format historique du JSON : {"pertinence": 6.8, ..., "capacite_argumentation": 6.3}
      - format alternatif : {"score_pertinence": 6.8, ..., "score_argumentation": 6.3}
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
            value = md.get(_BENCHMARK_HASH_META_KEY)
            if isinstance(value, str) and value:
                return value
    except Exception as e:
        logger.debug("Lecture hash collection échouée : %s", str(e))
    return None


# ---------------------------------------------------------------------------
# Chargement et indexation des benchmarks
# ---------------------------------------------------------------------------

def load_benchmarks_from_disk() -> list[dict[str, Any]]:
    """
    Charge le fichier JSON des scénarios validés.

    Returns:
        Liste des dictionnaires bruts du fichier JSON.
        Retourne une liste vide si le fichier est introuvable ou invalide.
    """
    if not BENCHMARK_FILE.exists():
        logger.warning(
            "Fichier de benchmarks introuvable : %s. "
            "Le RAG Few-Shot sera indisponible.",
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


def _is_collection_empty(collection) -> bool:
    """Vérifie si la collection ChromaDB est vide."""
    try:
        return collection.count() == 0
    except Exception:
        return True


def index_benchmarks_in_chromadb(
    benchmarks: list[dict[str, Any]],
) -> int:
    """
    Indexe les cas étalonnés dans la collection ChromaDB 'eval_benchmarks'.

    Indexation versionnée :
      - Un hash SHA-256 du fichier source est stocké dans les métadonnées de
        la collection.
      - Si la collection contient des données mais que le hash diffère du
        fichier actuel, la collection est purgée et ré-indexée.
      - Si le hash est identique, l'indexation est ignorée (pas de re-index).

    Chaque document a :
      - id : l'ID du benchmark (bench-001, etc.)
      - embedding : vectorisation question + réponse (concaténés, normalisés)
      - metadata : question, reference_answer, scores, justification

    Args:
        benchmarks: Liste des cas bruts depuis le JSON.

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

    # La collection existante provient d'une version antérieure non versionnée,
    # ou le fichier source a changé → purge et ré-indexation.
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
            logger.error(
                "Échec de la purge de la collection '%s' : %s",
                BENCHMARK_COLLECTION_NAME, str(e),
            )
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
        scores = _extract_benchmark_scores(bench.get("scores") or {})

        if not question or not reference_answer:
            logger.warning(
                "Benchmark %s ignoré : question ou réponse manquante.",
                bench_id,
            )
            continue

        # Le texte à vectoriser combine question + réponse (meilleure sémantique).
        # Format conforme à la connaissance de référence :
        #   "Recruteur : <question>\nCandidat :\n<réponse>"
        combined_text = f"Recruteur : {question}\nCandidat :\n{reference_answer}"

        # Robustesse (§8 audit) : un échec d'embedding sur un scénario ne doit
        # PAS bloquer l'indexation des autres documents. On loggue et on skip.
        try:
            embedding = _build_embedding(combined_text)
        except Exception as embed_err:
            logger.error(
                "Benchmark %s ignoré : échec génération embedding (%s).",
                bench_id,
                str(embed_err)[:200],
            )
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

    # ── Insertion par lots ─────────────────────────────────────────
    # ChromaDB Cloud (trychroma.com) limite chaque requête add()/upsert() à
    # 300 enregistrements (HTTP 422 "Quota exceeded"). Pour 380 scénarios,
    # une insertion unique échoue et la collection reste vide. On découpe
    # donc en lots de CHROMA_BATCH_SIZE (défaut 250) par appel add().
    batch_start: int = 0
    batch_size: int = max(1, CHROMA_BATCH_SIZE)
    total_inserted: int = 0
    try:
        # Les erreurs de typage ci-dessous sont des frictions connues avec
        # les stubs ChromaDB — identiques à matching_agent.py. OK à l'exécution.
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

    # Enregistre le hash source pour les prochaines exécutions
    try:
        collection.modify(metadata={_BENCHMARK_HASH_META_KEY: new_hash})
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


# ---------------------------------------------------------------------------
# Recherche sémantique
# ---------------------------------------------------------------------------

def search_similar_cases(
    question: str,
    top_k: int = TOP_K,
    answer: str = "",
) -> list[BenchmarkCase]:
    """
    Recherche les k cas étalonnés les plus similaires à une question donnée.

    La recherche s'effectue dans la collection ChromaDB 'eval_benchmarks'.
    L'embedding de requête est construit sur le même format que l'index
    (question + réponse) pour lever l'asymétrie index/requête. La distance
    L2 est convertie en similarité cosinus.

    Args:
        question: La question posée au candidat.
        top_k: Nombre de cas à retourner (défaut: RAG_TOP_K).
        answer: La réponse du candidat (optionnelle). Si fournie, la requête
            est vectorisée sur "question\nréponse" — identique à l'index.

    Returns:
        Liste des cas les plus similaires, triés par similarité décroissante.
        Vide si la collection est vide ou si la recherche échoue.
    """
    if not question or not question.strip():
        return []

    try:
        _, collection = get_chroma_client_and_collection(
            collection_name=BENCHMARK_COLLECTION_NAME,
        )

        if collection.count() == 0:
            logger.warning(
                "Collection '%s' vide. Vérifie que l'indexation a eu lieu.",
                BENCHMARK_COLLECTION_NAME,
            )
            return []

        # Même format textuel que l'indexation
        # ("Recruteur : <question>\nCandidat :\n<réponse>") : la similarité
        # est alors directement comparable à l'index.
        if answer and answer.strip():
            query_text = f"Recruteur : {question}\nCandidat :\n{answer}"
        else:
            query_text = f"Recruteur : {question}"
        query_embedding = _build_embedding(query_text)

        res = collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(top_k, collection.count()),
            include=["metadatas", "documents", "distances"],
        )

        raw_ids: list[str] = (res.get("ids") or [[]])[0]
        raw_metadatas: list[dict[str, Any]] = (res.get("metadatas") or [[]])[0]  # type: ignore[assignment]
        raw_documents: list[str] = (res.get("documents") or [[]])[0]
        raw_distances: list[float] = (res.get("distances") or [[]])[0]

        cases: list[BenchmarkCase] = []
        for i, bench_id in enumerate(raw_ids):
            md = raw_metadatas[i] if i < len(raw_metadatas) else {}
            doc_text = raw_documents[i] if i < len(raw_documents) else ""
            dist = raw_distances[i] if i < len(raw_distances) else 0.0

            # La référence est stockée dans les métadonnées (prioritaire),
            # avec fallback sur le document. Format du document :
            #   "Recruteur : <question>\nCandidat :\n<réponse>"
            reference_answer = _safe_str(md.get("reference_answer"))
            if not reference_answer and doc_text:
                if "Candidat :" in doc_text:
                    reference_answer = doc_text.split("Candidat :", 1)[1].strip()
                elif "\n" in doc_text:
                    reference_answer = doc_text.split("\n", 1)[1].strip()

            case = BenchmarkCase(
                id=bench_id,
                question=_safe_str(md.get("question")),
                reference_answer=reference_answer,
                scores={
                    "score_pertinence": _safe_float(md.get("score_pertinence")),
                    "score_clarte": _safe_float(md.get("score_clarte")),
                    "score_coherence": _safe_float(md.get("score_coherence")),
                    "score_maitrise_technique": _safe_float(md.get("score_maitrise_technique")),
                    "score_soft_skills": _safe_float(md.get("score_soft_skills")),
                    "score_argumentation": _safe_float(md.get("score_argumentation")),
                },
                justification=_safe_str(md.get("justification")),
                distance=float(dist),
                similarity=_distance_to_similarity(dist),
            )
            cases.append(case)

        # Tri par similarité décroissante (plus proche d'abord)
        cases.sort(key=lambda c: c.similarity, reverse=True)

        logger.debug(
            "Recherche RAG : %d cas trouvés pour la question (%.60s...)",
            len(cases), question,
        )
        return cases

    except Exception as e:
        logger.error("Échec de la recherche RAG : %s", str(e))
        return []


def build_rag_context_for_question(
    question: str,
    top_k: int = TOP_K,
    answer: str = "",
) -> RagContext:
    """
    Construit le contexte RAG complet pour une question donnée.

    Applique le seuil de similarité configurable (RAG_SIMILARITY_THRESHOLD) :
    seuls les cas avec similarity >= seuil sont inclus. Si aucun cas ne
    dépasse le seuil, le contexte est vide → le LLM évalue sans référence
    Few-Shot (le système ne bloque jamais).

    Args:
        question: La question posée au candidat.
        top_k: Nombre de cas similaires à considérer avant filtrage.
        answer: La réponse du candidat (optionnelle). Si fournie, la requête
            est vectorisée sur "question\nréponse" — identique à l'index.

    Returns:
        Un RagContext contenant la question et les cas similaires filtrés.
    """
    cases = search_similar_cases(question, top_k=top_k, answer=answer)

    if RAG_SIMILARITY_THRESHOLD > 0.0 and cases:
        kept = [c for c in cases if c.similarity >= RAG_SIMILARITY_THRESHOLD]
        if len(kept) < len(cases):
            logger.info(
                "Seuil de similarité %.2f : %d cas filtrés sur %d pour (%.60s...) "
                "(meilleure similarité = %.3f).",
                RAG_SIMILARITY_THRESHOLD,
                len(cases) - len(kept),
                len(cases),
                question,
                max(c.similarity for c in cases),
            )
        cases = kept
    elif RAG_SIMILARITY_THRESHOLD <= 0.0:
        logger.debug("Seuil de similarité désactivé (RAG_SIMILARITY_THRESHOLD <= 0).")

    return RagContext(
        question=question,
        similar_cases=cases,
    )


# ---------------------------------------------------------------------------
# Initialisation (appelée au prewarm)
# ---------------------------------------------------------------------------

def ensure_benchmarks_indexed() -> bool:
    """
    Garantit que les benchmarks sont chargés et indexés dans ChromaDB.

    Appeler cette fonction au démarrage (prewarm) pour éviter la latence
    au premier appel d'évaluation.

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


# ---------------------------------------------------------------------------
# Extraction des paires Q/R depuis la transcription LiveKit
# ---------------------------------------------------------------------------

def extract_qa_pairs(transcript: str) -> list[dict[str, str]]:
    """
    Extrait les paires Question/Réponse d'une transcription d'entretien.

    La transcription doit contenir des marqueurs AGENT: et CANDIDAT: (ou similaires).
    On regroupe chaque question de l'agent avec la réponse immédiate du candidat.

    Comportements :
      - Les segments consécutifs d'un même locuteur (interrompus par une ligne
        vide) sont fusionnés en un seul tour.
      - Si aucun marqueur n'est détecté, fallback sur une alternance ligne à
        ligne (agent, candidat, agent...).

    Args:
        transcript: La transcription brute de l'entretien.

    Returns:
        Liste de dicts {"question": str, "reponse": str} dans l'ordre chronologique.
    """
    import re

    if not transcript or not transcript.strip():
        return []

    # Patterns de marqueurs (compatibles avec nlp_evaluator.py)
    agent_patterns = [
        r"(?:AGENT|Professeur\s*Penpen|Recruteur|Assistant)\s*[:：]\s*",
        r"^\[AGENT\]\s*",
        r"^AGENT:\s*",
    ]
    candidat_patterns = [
        r"(?:CANDIDAT|Interlocuteur|Candidat|Vous|User)\s*[:：]\s*",
        r"^\[CANDIDAT\]\s*",
        r"^CANDIDAT:\s*",
        r"^USER:\s*",
    ]

    agent_re = re.compile("|".join(agent_patterns), re.IGNORECASE | re.MULTILINE)
    candidat_re = re.compile("|".join(candidat_patterns), re.IGNORECASE | re.MULTILINE)

    lines = transcript.split("\n")
    turns: list[tuple[str, str]] = []  # (speaker: "agent"|"candidat", text)

    def flush(speaker: str, buffer: list[str]) -> None:
        """Flushe le buffer courant, en fusionnant les segments consécutifs du même locuteur."""
        text = " ".join(buffer).strip()
        if not text:
            return
        if turns and turns[-1][0] == speaker:
            prev_speaker, prev_text = turns[-1]
            turns[-1] = (prev_speaker, prev_text + " " + text)
        else:
            turns.append((speaker, text))

    current_speaker: Optional[str] = None
    current_buffer: list[str] = []

    for line in lines:
        stripped = line.strip()
        if not stripped:
            if current_buffer and current_speaker:
                flush(current_speaker, current_buffer)
                current_buffer = []
                current_speaker = None
            continue

        if agent_re.match(stripped):
            if current_buffer and current_speaker:
                flush(current_speaker, current_buffer)
            current_buffer = [agent_re.sub("", stripped).strip()]
            current_speaker = "agent"
        elif candidat_re.match(stripped):
            if current_buffer and current_speaker:
                flush(current_speaker, current_buffer)
            current_buffer = [candidat_re.sub("", stripped).strip()]
            current_speaker = "candidat"
        else:
            current_buffer.append(stripped)

    if current_buffer and current_speaker:
        flush(current_speaker, current_buffer)

    # Fallback : aucun marqueur détecté → alternance ligne à ligne
    if not any(s == "agent" for s, _ in turns) and not any(s == "candidat" for s, _ in turns):
        turns = []
        for i, line in enumerate(lines):
            stripped = line.strip()
            if not stripped:
                continue
            speaker = "agent" if i % 2 == 0 else "candidat"
            flush(speaker, [stripped])

    # Reconstruire les paires Q/R : chaque question agent → réponse candidat suivante
    qa_pairs: list[dict[str, str]] = []
    i = 0
    while i < len(turns) - 1:
        speaker, text = turns[i]
        if speaker == "agent":
            # Prochain tour candidat
            for j in range(i + 1, len(turns)):
                if turns[j][0] == "candidat":
                    qa_pairs.append({
                        "question": text,
                        "reponse": turns[j][1],
                    })
                    break
        i += 1

    # Si toujours pas de paires, on prend tout le texte des candidats comme une seule réponse
    if not qa_pairs:
        all_candidat = " ".join(t for s, t in turns if s == "candidat")
        all_agent = " ".join(t for s, t in turns if s == "agent")
        if all_agent and all_candidat:
            qa_pairs.append({
                "question": all_agent,
                "reponse": all_candidat,
            })

    logger.info("Extraction Q/R : %d paires trouvées dans la transcription.", len(qa_pairs))
    return qa_pairs
