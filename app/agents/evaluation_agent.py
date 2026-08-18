"""
Agent d'évaluation RAG Few-Shot pour les entretiens candidats.

Abandonne le modèle supervisé classique (CustomMLEvaluator) au profit d'une
approche RAG Few-Shot avec ChromaDB :

1. Pour chaque échange Q/R de la transcription LiveKit, recherche sémantiquement
   les 3 cas étalonnés les plus similaires dans ChromaDB (collection eval_benchmarks).
2. Injecte ces cas dans le prompt du LLM comme exemples d'étalonnage Few-Shot.
3. Le LLM évalue la réponse du candidat en la comparant aux références,
   attribue les scores sur 6 critères et justifie sa décision.
4. Agrège les notes de chaque question, calcule les moyennes globales
   et enregistre la synthèse dans MongoDB.

Flux appelant :
  evaluate_interview(transcript, participant_identity) → dict with scores, feedback, report
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional
from uuid import uuid4

from app.services.eval_rag_service import (
    ensure_benchmarks_indexed,
    extract_qa_pairs,
    build_rag_context_for_question,
    RagContext,
    TOP_K,
)
from app.infrastructure.providers.gemini_llm import build_evaluation_llm
from app.config.database import get_database
from app.models.schemas import EvaluationSchema

logger = logging.getLogger("smartrecrut-ai-agent")

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------

# Nombre de cas étalonnés à inclure par question — configurable via
# la variable d'environnement RAG_TOP_K (voir eval_rag_service.TOP_K).
RAG_TOP_K: int = TOP_K


# ---------------------------------------------------------------------------
# Résolution du candidat
# ---------------------------------------------------------------------------

async def resolve_candidat_doc(identity: str) -> Optional[dict[str, Any]]:
    """
    Résout un identifiant candidat (ObjectId, uuid ou email) vers le document MongoDB.

    Ordre de résolution :
      1. ObjectId (mongo _id complets)
      2. Champ uuid (uuid ChromaDB)
      3. Champ email

    Returns:
        Le document candidat MongoDB, ou None si introuvable.
    """
    if not identity or not identity.strip():
        return None

    db = get_database()
    from bson import ObjectId

    identity = identity.strip()

    # 1) ObjectId
    if ObjectId.is_valid(identity):
        doc = await db.candidats.find_one({"_id": ObjectId(identity)})
        if doc is not None:
            return doc

    # 2) Préfixe ObjectId — le room_name LiveKit tronque l'ObjectId à 12 chars
    #    (format recrut-XXXX-interview). On cherche par préfixe hex.
    hex_chars = set("0123456789abcdefABCDEF")
    if len(identity) >= 6 and all(c in hex_chars for c in identity):
        try:
            import re
            cursor = db.candidats.find(
                {
                    "$expr": {
                        "$regexMatch": {
                            "input": {"$toString": "$_id"},
                            "pattern": f"^{re.escape(identity)}",
                        }
                    }
                }
            ).limit(1)
            docs = [d async for d in cursor]
            if docs:
                return docs[0]
        except Exception as e:
            logger.debug("Recherche par préfixe ObjectId échouée pour %s: %s", identity, str(e))

    # 3) uuid
    doc = await db.candidats.find_one({"uuid": identity})
    if doc is not None:
        return doc

    # 4) email
    doc = await db.candidats.find_one({"email": identity})
    if doc is not None:
        return doc

    return None


# ---------------------------------------------------------------------------
# Types internes
# ---------------------------------------------------------------------------

@dataclass
class QuestionEvaluation:
    """Évaluation d'une question/réponse individuelle avec contexte RAG."""

    question: str
    reponse: str
    rag_context: RagContext

    # Scores attribués par le LLM (None si l'évaluation a échoué)
    score_pertinence: Optional[float] = None
    score_clarte: Optional[float] = None
    score_coherence: Optional[float] = None
    score_maitrise_technique: Optional[float] = None
    score_soft_skills: Optional[float] = None
    score_argumentation: Optional[float] = None

    # Feedback qualitatif
    commentaire: str = ""
    forces: list[str] = field(default_factory=list)
    faiblesses: list[str] = field(default_factory=list)

    # Erreur d'évaluation LLM (si présente, les scores restent None)
    evaluation_error: str = ""

    def to_scores_dict(self) -> dict[str, Optional[float]]:
        return {
            "score_pertinence": self.score_pertinence,
            "score_clarte": self.score_clarte,
            "score_coherence": self.score_coherence,
            "score_maitrise_technique": self.score_maitrise_technique,
            "score_soft_skills": self.score_soft_skills,
            "score_argumentation": self.score_argumentation,
        }

    def is_evaluated(self) -> bool:
        """True si tous les scores ont été attribués par le LLM."""
        return (
            self.score_pertinence is not None
            and self.score_clarte is not None
            and self.score_coherence is not None
            and self.score_maitrise_technique is not None
            and self.score_soft_skills is not None
            and self.score_argumentation is not None
        )

    def moyenne(self) -> float:
        """Moyenne des scores attribués (ignore les critères None)."""
        scores = [s for s in self.to_scores_dict().values() if s is not None]
        if not scores:
            return 0.0
        return sum(scores) / len(scores)


def _compute_recommandation_fallback(moyenne_generale: float) -> str:
    """
    Recommandation déterministe basée sur la moyenne générale.

    Utilisée lorsque la recommandation du LLM est absente, illisible ou en
    échec : le rapport doit TOUJOURS contenir une décision exploitable par
    le recruteur humain (jamais bloqué sur "En attente" après une évaluation).

    Barème (aligné sur le frontend historique) :
      - >= 7.0  → "A recruter"
      - >= 4.0  → "Revoir"
      - <  4.0  → "Rejeter"
    """
    if moyenne_generale >= 7.0:
        return "A recruter"
    if moyenne_generale >= 4.0:
        return "Revoir"
    return "Rejeter"


def _normalize_recommandation(recommandation: str, moyenne_generale: float) -> str:
    """
    Normalise la recommandation brute du LLM vers l'une des 3 valeurs métier.

    Accepte les variantes françaises/typos courantes produites par le LLM
    ("À recruter", "A recruter", "Recruter", "Revoir", "A revoir",
    "Rejeter", "Rejeté", "Ne pas recruter", ...). Si aucune correspondance,
    retombe sur le barème déterministe basé sur la moyenne générale.
    """
    if not recommandation or not recommandation.strip():
        return _compute_recommandation_fallback(moyenne_generale)

    norm = recommandation.strip().lower()
    norm = norm.replace("à", "a").replace("é", "e").replace("è", "e")

    if any(token in norm for token in ("recruter", "recrute", "recruiter", "embaucher")):
        # Exclut les formulations négatives (ne pas recruter, pas recruter)
        negations = ("ne pas recruter", "pas recruter", "ne pas embaucher", "pas embaucher")
        if any(negation in norm for negation in negations):
            return "Rejeter"
        return "A recruter"

    if any(token in norm for token in ("revoir", "a revoir", "a re examiner", "re-examiner", "reexaminer")):
        return "Revoir"

    if any(token in norm for token in ("rejet", "rejeter", "rejeté", "rejecte", "ecarter", "écarter", "refuser", "refuse")):
        return "Rejeter"

    # Aucune correspondance → barème déterministe
    logger.warning(
        "Recommandation LLM non reconnue (%r) — repli sur le barème déterministe (moyenne=%.2f).",
        recommandation, moyenne_generale,
    )
    return _compute_recommandation_fallback(moyenne_generale)


@dataclass
class EvaluationReport:
    """Rapport d'évaluation complet, agrégé sur toutes les questions."""

    # Identité
    candidat_email: str = ""
    candidat_nom: str = ""

    # Scores par question
    evaluations: list[QuestionEvaluation] = field(default_factory=list)

    # Moyennes globales
    moyenne_pertinence: float = 0.0
    moyenne_clarte: float = 0.0
    moyenne_coherence: float = 0.0
    moyenne_maitrise_technique: float = 0.0
    moyenne_soft_skills: float = 0.0
    moyenne_argumentation: float = 0.0
    moyenne_generale: float = 0.0

    # Synthèse globale générée par le LLM
    synthese_globale: str = ""
    forces_globales: list[str] = field(default_factory=list)
    faiblesses_globales: list[str] = field(default_factory=list)
    recommandation: str = "En attente"
    recommandation_justification: str = ""

    def compute_averages(self) -> None:
        """
        Calcule les moyennes globales à partir des évaluations individuelles.

        Les évaluations dont les scores sont None (échec LLM) sont exclues :
        chaque critère est moyenné sur le nombre d'évaluations qui l'ont produit.
        """
        evaluated = [e for e in self.evaluations if e.is_evaluated()]
        if not evaluated:
            return

        def _mean(getter) -> float:
            values = [getter(e) for e in evaluated]
            values = [v for v in values if v is not None]
            if not values:
                return 0.0
            return sum(values) / len(values)

        n = len(evaluated)
        self.moyenne_pertinence = _mean(lambda e: e.score_pertinence)
        self.moyenne_clarte = _mean(lambda e: e.score_clarte)
        self.moyenne_coherence = _mean(lambda e: e.score_coherence)
        self.moyenne_maitrise_technique = _mean(lambda e: e.score_maitrise_technique)
        self.moyenne_soft_skills = _mean(lambda e: e.score_soft_skills)
        self.moyenne_argumentation = _mean(lambda e: e.score_argumentation)
        self.moyenne_generale = (
            self.moyenne_pertinence
            + self.moyenne_clarte
            + self.moyenne_coherence
            + self.moyenne_maitrise_technique
            + self.moyenne_soft_skills
            + self.moyenne_argumentation
        ) / 6 if n > 0 else 0.0

    def to_persist_dict(self, transcript: str) -> dict[str, Any]:
        """
        Convertit le rapport en dictionnaire pour la persistence MongoDB.
        Compatible avec le schéma d'évaluation existant (EvaluationSchema).

        Le rapport est STRUCTURÉ et exploitable par le recruteur humain :
        - scores globaux sur les 6 critères
        - synthèse globale + forces/faiblesses
        - décision (recommandation) + justificatif de la décision
        - détail par question avec les justificatifs de chaque score (commentaire)
        """
        return {
            "id": str(uuid4()),
            "score_pertinence": round(self.moyenne_pertinence, 2),
            "score_clarte": round(self.moyenne_clarte, 2),
            "score_coherence": round(self.moyenne_coherence, 2),
            "score_maitrise_technique": round(self.moyenne_maitrise_technique, 2),
            "score_soft_skills": round(self.moyenne_soft_skills, 2),
            "score_argumentation": round(self.moyenne_argumentation, 2),
            "moyenne_generale": round(self.moyenne_generale, 2),
            "commentaires_ia": self.synthese_globale,
            "forces": self.forces_globales,
            "faiblesses": self.faiblesses_globales,
            "synthese": self.synthese_globale,
            "decision": self.recommandation,
            "decision_justification": self.recommandation_justification,
            "decision_date": None,
            "decision_commentaire": None,
            "transcription_complete": transcript,
            "date_entretien": datetime.now(timezone.utc).isoformat(),
            "evaluations_detail": [
                {
                    "question": e.question,
                    "reponse": e.reponse,
                    "scores": e.to_scores_dict(),
                    # Justificatif des scores par question (4 sections)
                    "commentaire": e.commentaire,
                    "forces": e.forces,
                    "faiblesses": e.faiblesses,
                }
                for e in self.evaluations
            ],
        }


# ---------------------------------------------------------------------------
# Extraction JSON du LLM
# ---------------------------------------------------------------------------

def _extract_json_object(text: str) -> str:
    """Extrait le premier objet JSON valide d'une chaîne LLM."""
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("JSON non trouvé dans la réponse LLM.")
    return text[start : end + 1]


# ---------------------------------------------------------------------------
# Prompt système Few-Shot
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """Tu es un évaluateur d'entretien expert, spécialisé dans l'évaluation objective des réponses de candidats.

MÉTHODE D'ÉVALUATION :
Tu reçois :
1. Une QUESTION posée au candidat
2. La RÉPONSE du candidat
3. Des CAS ÉTALONNÉS (un ou plusieurs) qui sont les références les plus proches de cette question

Tu dois évaluer la réponse du candidat en la COMPARANT aux cas étalonnés fournis.
Utilise ces références comme barème d'étalonnage pour chaque critère.
Si aucun cas étalonné n'est fourni, évalue la réponse selon les critères définis,
uniquement à partir de tes connaissances générales, sans inventer de référence.

CRITÈRES D'ÉVALUATION (note sur 10) :

1. **Pertinence** — Le candidat répond-il précisément à la question posée ?
   Compare avec la réponse de référence : le candidat couvre-t-il les mêmes points clés ?

2. **Clarté** — La réponse est-elle structurée, claire et compréhensible ?
   Compare la structure avec les exemples de référence.

3. **Cohérence** — La réponse est-elle logique et cohérente avec le profil du candidat ?
   Y a-t-il des contradictions ou incohérences ?

4. **Maîtrise Technique** — Le candidat utilise-t-il le vocabulaire technique approprié ?
   Compare la précision technique avec les références.

5. **Soft Skills** — Le candidat démontre-t-il des compétences relationnelles ?
   (Communication, écoute, capacité à se remettre en question, travail d'équipe)

6. **Argumentation** — Le candidat justifie-t-il ses réponses avec des exemples concrets ?
   Compare la richesse des exemples avec les cas étalonnés.

FORMAT DE RÉPONSE — Tu DOIS retourner UNIQUEMENT un objet JSON valide :

{{
  "score_pertinence": <float 0-10>,
  "score_clarte": <float 0-10>,
  "score_coherence": <float 0-10>,
  "score_maitrise_technique": <float 0-10>,
  "score_soft_skills": <float 0-10>,
  "score_argumentation": <float 0-10>,
  "commentaire": "<analyse comparative concise (2-3 phrases)>",
  "forces": ["<force 1>", "<force 2>", ...],
  "faiblesses": ["<faiblesse 1>", "<faiblesse 2>", ...]
}}

RÈGLES IMPORTANTES :
- Les scores DOIVENT être cohérents avec les écarts observés par rapport aux cas étalonnés.
- Si la réponse du candidat est MEILLEURE que la référence, note au-dessus.
- Si la réponse est INFÉRIEURE, note en dessous.
- Les forces et faiblesses doivent être spécifiques et concrètes, pas génériques.
- Sois objectif et juste. N'hésite pas à être exigeant mais toujours constructif.
- Ne renvoie que le JSON, rien d'autre."""


def _build_evaluation_prompt(
    question: str,
    reponse: str,
    rag_context: RagContext,
) -> str:
    """
    Construit le prompt utilisateur avec le contexte RAG Few-Shot.

    Args:
        question: La question posée au candidat.
        reponse: La réponse du candidat.
        rag_context: Contexte RAG avec les cas similaires.

    Returns:
        Le prompt prêt à être envoyé au LLM.
    """
    parts: list[str] = [
        "=== QUESTION POSÉE ===",
        question,
        "",
        "=== RÉPONSE DU CANDIDAT ===",
        reponse,
        "",
    ]

    # Ajout du contexte Few-Shot si disponible
    few_shot_block = rag_context.to_few_shot_prompt_block()
    if few_shot_block:
        parts.append(few_shot_block)
    else:
        logger.warning(
            "Aucun cas étalonné trouvé pour cette question. "
            "L'évaluation sera faite sans référence Few-Shot."
        )

    parts.append("")
    parts.append(
        "Évalue maintenant la réponse du candidat selon les critères définis. "
        "Retourne UNIQUEMENT le JSON."
    )

    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Évaluation d'une question individuelle via LLM
# ---------------------------------------------------------------------------

async def _evaluate_single_qa(
    question: str,
    reponse: str,
) -> QuestionEvaluation:
    """
    Évalue une paire Q/R individuelle via LLM avec contexte RAG Few-Shot.

    Args:
        question: La question posée.
        reponse: La réponse du candidat.

    Returns:
        QuestionEvaluation avec les scores et le feedback.
    """
    # Construit le contexte RAG (la réponse est incluse dans l'embedding de
    # requête pour rester symétrique avec l'index question+réponse)
    rag_context = build_rag_context_for_question(question, top_k=RAG_TOP_K, answer=reponse)

    # Construit le prompt
    prompt = _build_evaluation_prompt(question, reponse, rag_context)

    eval_result = QuestionEvaluation(
        question=question,
        reponse=reponse,
        rag_context=rag_context,
    )

    try:
        # Appel LLM Gemini 3.1 Pro Preview (RAG Few-Shot)
        llm = build_evaluation_llm()
        raw_text = await llm.generate(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=prompt,
        )
        raw_text = raw_text.strip()
        parsed = json.loads(_extract_json_object(raw_text))

        # Bornage des scores sur 0-10 ; champ absent → scores None (question
        # considérée comme non évaluée, exclue des moyennes).
        def _score(value: Any) -> Optional[float]:
            try:
                score = float(value)
            except (TypeError, ValueError):
                return None
            return max(0.0, min(10.0, score))

        eval_result.score_pertinence = _score(parsed.get("score_pertinence"))
        eval_result.score_clarte = _score(parsed.get("score_clarte"))
        eval_result.score_coherence = _score(parsed.get("score_coherence"))
        eval_result.score_maitrise_technique = _score(parsed.get("score_maitrise_technique"))
        eval_result.score_soft_skills = _score(parsed.get("score_soft_skills"))
        eval_result.score_argumentation = _score(parsed.get("score_argumentation"))
        eval_result.commentaire = str(parsed.get("commentaire", ""))
        eval_result.forces = parsed.get("forces", [])
        eval_result.faiblesses = parsed.get("faiblesses", [])
        eval_result.evaluation_error = ""

    except Exception as e:
        logger.error(
            "Évaluation LLM échouée pour la question (%.50s...): %s",
            question, str(e),
        )
        # En cas d'échec, les scores restent None : la question est marquée
        # comme non évaluée et sera exclue des moyennes globales.
        eval_result.evaluation_error = str(e)[:200]
        eval_result.commentaire = f"Erreur lors de l'évaluation LLM : {str(e)[:100]}"

    return eval_result


# ---------------------------------------------------------------------------
# Synthèse globale via LLM
# ---------------------------------------------------------------------------

SYNTHESE_PROMPT = """Tu es un recruteur expert qui rédige une synthèse de fin d'entretien.

Tu reçois les évaluations détaillées de chaque question posée pendant l'entretien.
Tu dois produire une synthèse globale en t'appuyant sur les scores et commentaires.

FORMAT DE RÉPONSE — Retourne UNIQUEMENT ce JSON :

{{
  "synthese_globale": "Synthèse concise (3-5 phrases) résumant le profil du candidat, ses points forts et axes d'amélioration",
  "forces_globales": ["force 1", "force 2", ...],
  "faiblesses_globales": ["faiblesse 1", "faiblesse 2", ...],
  "recommandation": "A recruter" | "Revoir" | "Rejeter",
  "recommandation_justification": "Explication concise de la recommandation"
}}"""


async def _generate_synthese(
    evaluations: list[QuestionEvaluation],
) -> dict[str, Any]:
    """
    Génère la synthèse globale via LLM à partir des évaluations individuelles.

    Args:
        evaluations: Liste des évaluations par question.

    Returns:
        Dict avec synthese_globale, forces_globales, faiblesses_globales, recommandation.
    """
    if not evaluations:
        return {
            "synthese_globale": "Aucune évaluation disponible.",
            "forces_globales": [],
            "faiblesses_globales": [],
            "recommandation": "En attente",
            "recommandation_justification": "",
        }

    # Prépare un résumé des évaluations pour le LLM
    resume_lines = ["Synthèse des évaluations par question :", ""]
    for i, e in enumerate(evaluations, 1):
        resume_lines.append(f"Question {i}: {e.question[:80]}...")
        resume_lines.append(f"Moyenne : {e.moyenne():.1f}/10")
        resume_lines.append(f"Forces : {'; '.join(e.forces[:2])}")
        resume_lines.append(f"Faiblesses : {'; '.join(e.faiblesses[:2])}")
        resume_lines.append(f"Commentaire : {e.commentaire[:150]}")
        resume_lines.append("")

    resume_lines.append("Moyennes globales :")
    scores_dict = {}
    for e in evaluations:
        for k, v in e.to_scores_dict().items():
            scores_dict.setdefault(k, []).append(v)

    for k, v_list in scores_dict.items():
        # Ignore les critères None (évaluations échouées)
        numeric_scores = [v for v in v_list if v is not None]
        if numeric_scores:
            resume_lines.append(f"  {k} : {sum(numeric_scores)/len(numeric_scores):.2f}/10")

    resume_text = "\n".join(resume_lines)

    default_result = {
        "synthese_globale": "Synthèse générée automatiquement à partir des scores.",
        "forces_globales": [],
        "faiblesses_globales": [],
        "recommandation": "En attente",
        "recommandation_justification": "",
    }

    try:
        # Appel LLM Gemini 3.1 Pro Preview (synthèse globale)
        llm = build_evaluation_llm()
        raw_text = await llm.generate(
            system_prompt=SYNTHESE_PROMPT,
            user_prompt=resume_text,
        )
        raw_text = raw_text.strip()
        parsed = json.loads(_extract_json_object(raw_text))

        return {
            "synthese_globale": str(parsed.get("synthese_globale", default_result["synthese_globale"])),
            "forces_globales": parsed.get("forces_globales", []),
            "faiblesses_globales": parsed.get("faiblesses_globales", []),
            "recommandation": str(parsed.get("recommandation", default_result["recommandation"])),
            "recommandation_justification": str(parsed.get("recommandation_justification", "")),
        }
    except Exception as e:
        logger.error("Génération de synthèse LLM échouée : %s", str(e))
        return default_result


# ---------------------------------------------------------------------------
# Fonction principale : évaluation complète de l'entretien
# ---------------------------------------------------------------------------

async def evaluate_interview(
    *,
    transcript: str,
    participant_identity: str,
) -> Optional[str]:
    """
    Évalue un entretien complet via l'approche RAG Few-Shot.

    Flux :
    1. Garantit que les benchmarks sont indexés dans ChromaDB.
    2. Extrait les paires Q/R de la transcription.
    3. Pour chaque paire : recherche RAG + évaluation LLM Few-Shot.
    4. Agrège les scores et génère la synthèse globale.
    5. Persiste le rapport complet dans MongoDB.
    6. Retourne l'ID de l'évaluation créée.

    Args:
        transcript: Transcription complète de l'entretien LiveKit.
        participant_identity: Identifiant du candidat (email ou nom).

    Returns:
        L'ID de l'évaluation créée, ou None si échec.
    """
    # ── 1) Indexation des benchmarks ──────────────────────────────
    # Retry forcé (CORRECTIF AUDIT) : si l'indexation a échoué au prewarm ou
    # au premier appel, on réessaie avec une purge/re-création de la collection
    # avant de dégrader vers l'évaluation sans contexte Few-Shot.
    try:
        indexed = ensure_benchmarks_indexed()
        if not indexed:
            logger.warning(
                "Indexation des benchmarks RAG indisponible au premier essai. "
                "Nouvelle tentative forcée..."
            )
            try:
                from app.services.eval_rag_service import (
                    load_benchmarks_from_disk,
                    index_benchmarks_in_chromadb,
                )
                benchmarks = load_benchmarks_from_disk()
                if benchmarks:
                    count = index_benchmarks_in_chromadb(benchmarks)
                    indexed = count > 0
                    if indexed:
                        logger.info(
                            "Nouvelle tentative d'indexation réussie : %d benchmarks.",
                            count,
                        )
            except Exception as retry_err:
                logger.warning("Retry indexation échoué : %s", str(retry_err)[:200])
        if not indexed:
            logger.warning(
                "Indexation des benchmarks RAG indisponible. "
                "L'évaluation se fera sans contexte Few-Shot."
            )
    except Exception as e:
        logger.warning("Échec indexation benchmarks : %s", str(e))

    # ── 2) Extraction Q/R ─────────────────────────────────────────
    qa_pairs = extract_qa_pairs(transcript)

    if not qa_pairs:
        logger.warning(
            "Aucune paire Q/R extraite de la transcription. "
            "Impossible d'évaluer un entretien vide."
        )
        return None

    logger.info("Évaluation RAG Few-Shot : %d paires Q/R à traiter.", len(qa_pairs))

    # ── 3) Évaluation de chaque question ──────────────────────────
    evaluations: list[QuestionEvaluation] = []
    for i, qa in enumerate(qa_pairs):
        logger.info(
            "Évaluation question %d/%d : %.60s...",
            i + 1, len(qa_pairs), qa["question"],
        )
        eval_result = await _evaluate_single_qa(
            question=qa["question"],
            reponse=qa["reponse"],
        )
        evaluations.append(eval_result)

        if eval_result.is_evaluated():
            logger.info(
                "  → Scores : p=%.1f c=%.1f co=%.1f mt=%.1f ss=%.1f a=%.1f | moyenne=%.1f",
                eval_result.score_pertinence,
                eval_result.score_clarte,
                eval_result.score_coherence,
                eval_result.score_maitrise_technique,
                eval_result.score_soft_skills,
                eval_result.score_argumentation,
                eval_result.moyenne(),
            )
        else:
            logger.warning(
                "  → Question non évaluée (erreur LLM : %.80s)",
                eval_result.evaluation_error or "scores absents",
            )

    # ── 4) Agrégation et synthèse ─────────────────────────────────
    report = EvaluationReport(
        candidat_email=participant_identity.strip(),
        candidat_nom=participant_identity.strip(),
        evaluations=evaluations,
    )
    report.compute_averages()

    # Génération de la synthèse globale via LLM
    synthese_result = await _generate_synthese(evaluations)
    report.synthese_globale = synthese_result.get("synthese_globale", "")
    report.forces_globales = synthese_result.get("forces_globales", [])
    report.faiblesses_globales = synthese_result.get("faiblesses_globales", [])
    report.recommandation_justification = synthese_result.get("recommandation_justification", "")

    # Normalisation de la recommandation : le LLM peut retourner une variante
    # ("À recruter", "Rejeté", "En attente", etc.). On force l'une des 3 valeurs
    # métier (A recruter | Revoir | Rejeter). Si la valeur est illisible ou que
    # le LLM a échoué, un barème DÉTERMINISTE basé sur la moyenne générale prend
    # le relais — le rapport ne reste JAMAIS bloqué sur "En attente" une fois
    # l'évaluation terminée.
    raw_recommandation = str(synthese_result.get("recommandation", "") or "")
    report.recommandation = _normalize_recommandation(
        raw_recommandation,
        report.moyenne_generale,
    )

    if raw_recommandation and raw_recommandation.strip().lower() != report.recommandation.lower():
        logger.info(
            "Recommandation LLM normalisée : %r → %r",
            raw_recommandation,
            report.recommandation,
        )

    # Justificatif par défaut si le LLM n'en a pas fourni : le recruteur humain
    # doit toujours comprendre POURQUOI cette décision a été prise.
    if not report.recommandation_justification.strip():
        report.recommandation_justification = (
            f"Decision basee sur la moyenne generale de {report.moyenne_generale:.2f}/10 "
            f"(pertinence {report.moyenne_pertinence:.1f}, clarte {report.moyenne_clarte:.1f}, "
            f"coherence {report.moyenne_coherence:.1f}, maitrise technique "
            f"{report.moyenne_maitrise_technique:.1f}, soft skills {report.moyenne_soft_skills:.1f}, "
            f"argumentation {report.moyenne_argumentation:.1f})."
        )

    logger.info(
        "Synthèse globale : moyenne=%.2f, recommandation=%s",
        report.moyenne_generale,
        report.recommandation,
    )

    # ── 5) Persistance MongoDB ────────────────────────────────────
    evaluation_dict = report.to_persist_dict(transcript)
    evaluation_id = evaluation_dict.get("id")

    try:
        db = get_database()

        # Résout le vrai document candidat (ObjectId complet, uuid ou email).
        # participant_identity peut être un ObjectId tronqué provenant du
        # room_name (ex: recrut-abc123def456-interview) : la résolution
        # via un ObjectId partiel échoue, on tente donc aussi par uuid/email.
        candidat_doc = await resolve_candidat_doc(participant_identity)

        if candidat_doc is not None:
            candidat_email = candidat_doc.get("email") or participant_identity.strip()
            candidat_nom = candidat_doc.get("nom") or participant_identity.strip()
            candidat_oid = candidat_doc.get("_id")

            await db.candidats.update_one(
                {"_id": candidat_oid},
                {
                    "$push": {"evaluations": evaluation_dict},
                    "$set": {
                        "decision_status": "EVALUATED",
                        "evaluation_status": "done",
                        "evaluation_scores": {
                            "score_pertinence": round(report.moyenne_pertinence, 2),
                            "score_clarte": round(report.moyenne_clarte, 2),
                            "score_coherence": round(report.moyenne_coherence, 2),
                            "score_maitrise_technique": round(report.moyenne_maitrise_technique, 2),
                            "score_soft_skills": round(report.moyenne_soft_skills, 2),
                            "score_argumentation": round(report.moyenne_argumentation, 2),
                        },
                        "decision": report.recommandation,
                    },
                },
            )
            logger.info(
                "Rapport RAG Few-Shot persisté dans MongoDB pour %s (id=%s, "
                "moyennes : p=%.2f c=%.2f co=%.2f mt=%.2f ss=%.2f a=%.2f | général=%.2f)",
                candidat_email,
                evaluation_id,
                report.moyenne_pertinence,
                report.moyenne_clarte,
                report.moyenne_coherence,
                report.moyenne_maitrise_technique,
                report.moyenne_soft_skills,
                report.moyenne_argumentation,
                report.moyenne_generale,
            )
        else:
            # Fallback : candidat inconnu → on crée un document via l'email
            candidat_email = participant_identity.strip()
            candidat_nom = participant_identity.strip()

            await db.candidats.update_one(
                {"email": candidat_email},
                {
                    "$push": {"evaluations": evaluation_dict},
                    "$set": {
                        "decision_status": "EVALUATED",
                        "evaluation_scores": {
                            "score_pertinence": round(report.moyenne_pertinence, 2),
                            "score_clarte": round(report.moyenne_clarte, 2),
                            "score_coherence": round(report.moyenne_coherence, 2),
                            "score_maitrise_technique": round(report.moyenne_maitrise_technique, 2),
                            "score_soft_skills": round(report.moyenne_soft_skills, 2),
                            "score_argumentation": round(report.moyenne_argumentation, 2),
                        },
                        "decision": report.recommandation,
                    },
                    "$setOnInsert": {
                        "nom": candidat_nom,
                        "email": candidat_email,
                        "telephone": None,
                        "cv_url": None,
                        "competences": [],
                        "created_at": datetime.now(timezone.utc),
                    },
                },
                upsert=True,
            )
            logger.info(
                "Rapport RAG Few-Shot persisté (candidat créé) pour %s (id=%s)",
                candidat_email,
                evaluation_id,
            )

        logger.info(
            "✓ ÉVALUATION TERMINÉE — candidat=%s (%s) | moyenne générale=%.2f/10 | "
            "recommandation=%s | scores: pertinence=%.1f, clarté=%.1f, cohérence=%.1f, "
            "maîtrise technique=%.1f, soft skills=%.1f, argumentation=%.1f | "
            "rapport id=%s",
            candidat_nom,
            candidat_email,
            report.moyenne_generale,
            report.recommandation,
            report.moyenne_pertinence,
            report.moyenne_clarte,
            report.moyenne_coherence,
            report.moyenne_maitrise_technique,
            report.moyenne_soft_skills,
            report.moyenne_argumentation,
            evaluation_id,
        )
        return evaluation_id

    except Exception as e:
        logger.error(
            "Échec de la persistence MongoDB du rapport pour %s : %s",
            participant_identity, str(e),
        )
        return None


# ---------------------------------------------------------------------------
# Fonction déclencheur en arrière-plan (compatible avec l'API existante)
# ---------------------------------------------------------------------------

def evaluate_interview_background(
    *,
    transcript: str,
    participant_identity: str,
    background_tasks: Any = None,
) -> None:
    """
    Déclenche l'évaluation RAG Few-Shot en arrière-plan.

    Compatible avec l'interface de l'ancienne fonction evaluate_interaction_background
    dans runner.py.

    Args:
        transcript: Transcription complète de l'entretien.
        participant_identity: Identifiant du candidat.
        background_tasks: FastAPI BackgroundTasks ou None.
    """
    import asyncio

    if background_tasks is not None:
        background_tasks.add_task(
            evaluate_interview,
            transcript=transcript,
            participant_identity=participant_identity,
        )
        return

    asyncio.create_task(
        evaluate_interview(
            transcript=transcript,
            participant_identity=participant_identity,
        )
    )
