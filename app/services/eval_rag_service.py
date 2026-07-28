"""
Service RAG Few-Shot pour l'évaluation des entretiens.

Charge les cas étalonnés depuis data/benchmarks/eval_benchmarks.json,
les stocke dans une collection ChromaDB dédiée (eval_benchmarks),
et fournit une recherche sémantique pour le Few-Shot prompting.

Flux :
1. Au premier appel, charge le fichier JSON et upsert dans ChromaDB (si collection vide).
2. Pour chaque question du transcript, recherche les 3 cas les plus similaires.
3. Retourne les cas avec leurs scores pour injection dans le prompt LLM.
"""

from __future__ import annotations

import json
import logging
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
TOP_K = 3  # nombre de cas étalonnés à retourner par question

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
    distance: float = 0.0  # distance ChromaDB (L2)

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
    """Contexte RAG pour une question donnée : les K cas les plus similaires."""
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
# Lazy singleton model (réutilise le même que matching_agent)
# ---------------------------------------------------------------------------

_MODEL: Optional[SentenceTransformer] = None


def _get_model() -> SentenceTransformer:
    global _MODEL
    if _MODEL is None:
        logger.info("Loading sentence-transformers model for RAG: all-MiniLM-L6-v2")
        _MODEL = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    return _MODEL


def _ensure_numpy_vector(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    if v.ndim != 1:
        v = v.reshape(-1)
    return v


def _build_embedding(text: str) -> np.ndarray:
    model = _get_model()
    vec = model.encode([text], normalize_embeddings=False, convert_to_numpy=True)[0]
    return _ensure_numpy_vector(vec)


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
    Upsert les cas étalonnés dans la collection ChromaDB 'eval_benchmarks'.

    Ne fait rien si la collection contient déjà des données (évite le re-index).
    Chaque document a :
      - id : l'ID du benchmark (bench-001, etc.)
      - embedding : vectorisation question + réponse (concaténés)
      - metadata : question, scores, justification

    Args:
        benchmarks: Liste des cas bruts depuis le JSON.

    Returns:
        Nombre d'éléments upsertés (0 si déjà indexé ou échec).
    """
    if not benchmarks:
        return 0

    try:
        _, collection = get_chroma_client_and_collection(
            collection_name=BENCHMARK_COLLECTION_NAME,
        )

        if not _is_collection_empty(collection):
            count = collection.count()
            logger.info(
                "Collection '%s' déjà indexée (%d documents). Skip re-index.",
                BENCHMARK_COLLECTION_NAME, count,
            )
            return 0

        ids: list[str] = []
        all_embeddings: list[list[float]] = []
        all_metadatas: list[dict[str, Any]] = []
        documents: list[str] = []

        for bench in benchmarks:
            bench_id = bench.get("id", f"bench-{len(ids)}")
            question = bench.get("question", "")
            reference_answer = bench.get("reference_answer", "")
            scores = bench.get("scores", {})
            justification = bench.get("justification", "")

            # Le texte à vectoriser combine question + réponse (meilleure sémantique)
            combined_text = f"{question}\n{reference_answer}"
            embedding = _build_embedding(combined_text)

            ids.append(bench_id)
            all_embeddings.append(embedding.tolist())
            all_metadatas.append({
                "question": question,
                "score_pertinence": scores.get("score_pertinence", 0.0),
                "score_clarte": scores.get("score_clarte", 0.0),
                "score_coherence": scores.get("score_coherence", 0.0),
                "score_maitrise_technique": scores.get("score_maitrise_technique", 0.0),
                "score_soft_skills": scores.get("score_soft_skills", 0.0),
                "score_argumentation": scores.get("score_argumentation", 0.0),
                "justification": justification,
            })
            documents.append(combined_text)

        # Les erreurs de typage ci-dessous sont des frictions connues avec
        # les stubs ChromaDB — identiques à matching_agent.py. OK à l'exécution.
        collection.add(
            ids=ids,
            embeddings=all_embeddings,  # type: ignore[arg-type]
            metadatas=all_metadatas,  # type: ignore[arg-type]
            documents=documents,
        )

        logger.info(
            "Indexation ChromaDB terminée : %d benchmarks dans '%s'.",
            len(ids), BENCHMARK_COLLECTION_NAME,
        )
        return len(ids)

    except Exception as e:
        logger.error("Échec de l'indexation ChromaDB des benchmarks : %s", str(e))
        return 0


# ---------------------------------------------------------------------------
# Recherche sémantique
# ---------------------------------------------------------------------------

def search_similar_cases(
    question: str,
    top_k: int = TOP_K,
) -> list[BenchmarkCase]:
    """
    Recherche les K cas étalonnés les plus similaires à une question donnée.

    La recherche s'effectue dans la collection ChromaDB 'eval_benchmarks'.
    L'embedding de la question est comparé aux embeddings (question+réponse)
    des benchmarks.

    Args:
        question: La question posée au candidat.
        top_k: Nombre de cas à retourner (défaut: 3).

    Returns:
        Liste des cas les plus similaires, triés par proximité croissante.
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

        query_embedding = _build_embedding(question)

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

            # Le document stocké est "question\nreference_answer" — on extrait la réponse
            reference_answer = ""
            if doc_text and "\n" in doc_text:
                reference_answer = doc_text.split("\n", 1)[1]

            # Extraction sécurisée des metadata (types ChromaDB ambigus)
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
            )
            cases.append(case)

        # Tri par distance croissante (plus proche d'abord)
        cases.sort(key=lambda c: c.distance)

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
) -> RagContext:
    """
    Construit le contexte RAG complet pour une question donnée.

    C'est la fonction principale à appeler depuis l'agent d'évaluation.

    Args:
        question: La question posée au candidat.
        top_k: Nombre de cas similaires à inclure.

    Returns:
        Un RagContext contenant la question et les cas similaires (prêt à être
        formaté en Few-Shot prompt block).
    """
    cases = search_similar_cases(question, top_k=top_k)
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
        indexed = index_benchmarks_in_chromadb(benchmarks)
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

    current_speaker: Optional[str] = None
    current_buffer: list[str] = []

    for line in lines:
        stripped = line.strip()
        if not stripped:
            if current_buffer and current_speaker:
                block = " ".join(current_buffer)
                turns.append((current_speaker, block))
                current_buffer = []
                current_speaker = None
            continue

        if agent_re.match(stripped):
            if current_buffer and current_speaker:
                turns.append((current_speaker, " ".join(current_buffer)))
            current_buffer = [agent_re.sub("", stripped).strip()]
            current_speaker = "agent"
        elif candidat_re.match(stripped):
            if current_buffer and current_speaker:
                turns.append((current_speaker, " ".join(current_buffer)))
            current_buffer = [candidat_re.sub("", stripped).strip()]
            current_speaker = "candidat"
        else:
            current_buffer.append(stripped)

    if current_buffer and current_speaker:
        turns.append((current_speaker, " ".join(current_buffer)))

    # Fallback : si aucun marqueur, on alterne
    if not any(s == "agent" for s, _ in turns) and not any(s == "candidat" for s, _ in turns):
        all_texts = [t for _, t in turns]
        turns = []
        for i, text in enumerate(all_texts):
            speaker = "agent" if i % 2 == 0 else "candidat"
            turns.append((speaker, text))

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
