"""
Module d'inférence NLP/ML pour l'évaluation automatique des entretiens.

CustomMLEvaluator :
- Charge le modèle entraîné depuis app/models/saved_models/evaluator_model.pkl
- Fallback sécurisé si le modèle est absent (scores neutres + extraction heuristique)
- Évalue 6 dimensions : pertinence, clarté, cohérence, maîtrise technique,
  soft skills, capacité d'argumentation
- Retourne forces, faiblesses et synthèse

Contrat : 100% asynchrone, tolérant à l'absence du fichier .pkl,
          jamais bloquant, jamais de crash.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger("smartrecrut-ai-agent")

# ---------------------------------------------------------------------------
# Chemins
# ---------------------------------------------------------------------------
_SAVED_MODELS_DIR = Path(__file__).resolve().parent.parent / "models" / "saved_models"
_MODEL_FILENAME = "evaluator_model.pkl"
_MODEL_PATH = _SAVED_MODELS_DIR / _MODEL_FILENAME

# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EvaluationScores:
    """Les 6 scores calculés par le modèle NLP/ML (ou le fallback)."""

    score_pertinence: float = 5.0
    score_clarte: float = 5.0
    score_coherence: float = 5.0
    score_maitrise_technique: float = 5.0
    score_soft_skills: float = 5.0
    score_argumentation: float = 5.0

    forces: list[str] = field(default_factory=list)
    faiblesses: list[str] = field(default_factory=list)
    synthese: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "score_pertinence": self.score_pertinence,
            "score_clarte": self.score_clarte,
            "score_coherence": self.score_coherence,
            "score_maitrise_technique": self.score_maitrise_technique,
            "score_soft_skills": self.score_soft_skills,
            "score_argumentation": self.score_argumentation,
            "forces": self.forces,
            "faiblesses": self.faiblesses,
            "synthese": self.synthese,
        }


# ---------------------------------------------------------------------------
# Helpers : segmentation des tours de parole
# ---------------------------------------------------------------------------

# Patterns pour identifier qui parle
_AGENT_PATTERNS = [
    r"(?:AGENT|Professeur\s*Penpen|Recruteur|Assistant)\s*[:：]\s*",
    r"^\[AGENT\]",
    r"^AGENT:",
]
_CANDIDAT_PATTERNS = [
    r"(?:CANDIDAT|Interlocuteur|Candidat|Vous|User)\s*[:：]\s*",
    r"^\[CANDIDAT\]",
    r"^CANDIDAT:",
    r"^USER:",
]

_AGENT_RE = re.compile("|".join(_AGENT_PATTERNS), re.IGNORECASE | re.MULTILINE)
_CANDIDAT_RE = re.compile("|".join(_CANDIDAT_PATTERNS), re.IGNORECASE | re.MULTILINE)


def _split_transcript(transcript: str) -> tuple[str, str]:
    """
    Sépare la transcription en deux blocs : agent (Professeur Penpen)
    et candidat.

    Stratégie :
    1. Si le texte contient des marqueurs explicites (AGENT:/CANDIDAT:),
       on segmente par tour.
    2. Sinon, on utilise une heuristique simple : on alterne les tours
       et on attribue les tours pairs à l'agent, impairs au candidat.

    Retourne (texte_agent, texte_candidat).
    """
    if not transcript or not transcript.strip():
        return "", ""

    text = transcript.strip()

    # Essaie d'abord une segmentation par marqueurs explicites
    agent_parts: list[str] = []
    candidat_parts: list[str] = []

    # Divise par lignes
    lines = text.split("\n")
    current_speaker: Optional[str] = None
    current_buffer: list[str] = []

    for line in lines:
        stripped = line.strip()
        if not stripped:
            if current_buffer and current_speaker:
                block = " ".join(current_buffer)
                if current_speaker == "agent":
                    agent_parts.append(block)
                else:
                    candidat_parts.append(block)
                current_buffer = []
                current_speaker = None
            continue

        # Détecte le locuteur
        if _AGENT_RE.match(stripped):
            if current_buffer and current_speaker:
                block = " ".join(current_buffer)
                if current_speaker == "agent":
                    agent_parts.append(block)
                else:
                    candidat_parts.append(block)
            current_buffer = [_AGENT_RE.sub("", stripped).strip()]
            current_speaker = "agent"
        elif _CANDIDAT_RE.match(stripped):
            if current_buffer and current_speaker:
                block = " ".join(current_buffer)
                if current_speaker == "agent":
                    agent_parts.append(block)
                else:
                    candidat_parts.append(block)
            current_buffer = [_CANDIDAT_RE.sub("", stripped).strip()]
            current_speaker = "candidat"
        else:
            current_buffer.append(stripped)

    # Flush le dernier buffer
    if current_buffer and current_speaker:
        block = " ".join(current_buffer)
        if current_speaker == "agent":
            agent_parts.append(block)
        else:
            candidat_parts.append(block)

    if agent_parts or candidat_parts:
        return "\n".join(agent_parts), "\n".join(candidat_parts)

    # Fallback : pas de marqueurs → on alterne ligne par ligne
    all_lines = [l.strip() for l in lines if l.strip()]
    agent_lines: list[str] = []
    cand_lines: list[str] = []

    # Heuristique : l'agent commence, puis alternance
    for i, line in enumerate(all_lines):
        if i % 2 == 0:
            agent_lines.append(line)
        else:
            cand_lines.append(line)

    return "\n".join(agent_lines), "\n".join(cand_lines)


# ---------------------------------------------------------------------------
# Fallback heuristique (quand le modèle .pkl est absent)
# ---------------------------------------------------------------------------

# Mots-clés techniques pour détecter le niveau de maîtrise
_TECH_KEYWORDS = {
    "python", "docker", "kubernetes", "aws", "gcp", "azure", "linux",
    "sql", "postgres", "mongodb", "redis", "fastapi", "django", "flask",
    "react", "angular", "vue", "node", "typescript", "javascript",
    "git", "ci/cd", "jenkins", "github", "terraform", "ansible",
    "machine learning", "deep learning", "nlp", "tensorflow", "pytorch",
    "api", "rest", "graphql", "microservices", "kafka", "rabbitmq",
    "agile", "scrum", "kanban", "jira", "confluence",
}

# Mots-clés soft skills
_SOFTSKILL_KEYWORDS = {
    "équipe", "team", "collaboration", "communication", "leadership",
    "gestion", "management", "projet", "project", "présentation",
    "client", "stakeholder", "négociation", "résolution", "problème",
    "autonome", "initiative", "créativité", "adaptation", "flexibilité",
    "mentorat", "formation", "coaching",
}

# Mots-clés argumentation
_ARGUMENTATION_KEYWORDS = {
    "parce que", "car", "en effet", "donc", "ainsi", "par conséquent",
    "cependant", "néanmoins", "toutefois", "d'une part", "d'autre part",
    "premièrement", "deuxièmement", "en conclusion", "pour illustrer",
    "par exemple", "c'est-à-dire", "autrement dit",
}

# Indicateurs de faiblesse (hésitations, imprécision)
_WEAKNESS_INDICATORS = [
    (r"\b(?:euh|hum|hein|ben|bah)\b", "Hésitations fréquentes"),
    (r"\b(?:je sais pas|j'sais pas|je ne sais pas)\b", "Manque d'assurance sur certains sujets"),
    (r"\b(?:peut-être|je crois|il me semble|je pense)\b", "Réponses parfois imprécises"),
    (r"\b(?:un peu|à peu près|environ|genre)\b", "Vocabulaire approximatif"),
]


def _count_keyword_matches(text: str, keywords: set[str]) -> int:
    """Compte combien de mots-clés distincts apparaissent dans le texte."""
    text_lower = text.lower()
    count = 0
    for kw in keywords:
        if kw in text_lower:
            count += 1
    return count


def _heuristic_evaluate(transcript: str) -> EvaluationScores:
    """
    Évaluation heuristique de secours (fallback).

    Utilise des règles simples basées sur :
    - La longueur et la densité du discours candidat
    - La présence de mots-clés techniques
    - Les marqueurs de soft skills et d'argumentation
    - Les indicateurs de faiblesse

    Retourne des scores entre 0.0 et 10.0, centrés autour de 5.0.
    """
    agent_text, candidat_text = _split_transcript(transcript)

    if not candidat_text or len(candidat_text) < 50:
        return EvaluationScores(
            score_pertinence=3.0,
            score_clarte=3.0,
            score_coherence=3.0,
            score_maitrise_technique=3.0,
            score_soft_skills=3.0,
            score_argumentation=3.0,
            forces=[],
            faiblesses=["Transcription trop courte pour une évaluation fiable."],
            synthese="Entretien trop bref. Impossible d'évaluer précisément le candidat.",
        )

    # --- Métriques de base ---
    word_count = len(candidat_text.split())
    avg_sentence_length = _avg_sentence_len(candidat_text)

    # --- Score pertinence (0-10) ---
    # Basé sur la densité d'information : mots uniques / mots totaux
    unique_words = len(set(candidat_text.lower().split()))
    lexical_density = unique_words / max(word_count, 1)
    pertinence = _clamp_score(lexical_density * 12.0)  # ~0.3-0.6 → 3.6-7.2

    # --- Score clarté (0-10) ---
    # Basé sur la longueur moyenne de phrase (trop court = haché, trop long = confus)
    if 10 <= avg_sentence_length <= 25:
        clarte = 7.0
    elif 5 <= avg_sentence_length <= 35:
        clarte = 5.5
    else:
        clarte = 4.0

    # --- Score cohérence (0-10) ---
    # Basé sur la présence de mots de liaison / connecteurs logiques
    connector_count = _count_keyword_matches(candidat_text, _ARGUMENTATION_KEYWORDS)
    coherence = _clamp_score(5.0 + connector_count * 0.8)

    # --- Score maîtrise technique (0-10) ---
    tech_count = _count_keyword_matches(candidat_text, _TECH_KEYWORDS)
    maitrise_technique = _clamp_score(4.0 + tech_count * 0.6)

    # --- Score soft skills (0-10) ---
    soft_count = _count_keyword_matches(candidat_text, _SOFTSKILL_KEYWORDS)
    soft_skills = _clamp_score(4.0 + soft_count * 0.7)

    # --- Score argumentation (0-10) ---
    arg_count = _count_keyword_matches(candidat_text, _ARGUMENTATION_KEYWORDS)
    argumentation = _clamp_score(4.0 + arg_count * 0.7)

    # --- Forces ---
    forces: list[str] = []
    if tech_count >= 4:
        forces.append(f"Bon vocabulaire technique ({tech_count} termes détectés)")
    if soft_count >= 3:
        forces.append("Bonne démonstration de compétences interpersonnelles")
    if arg_count >= 4:
        forces.append("Argumentation structurée avec connecteurs logiques")
    if len(candidat_text) > 500:
        forces.append("Réponses développées et détaillées")
    if not forces:
        forces.append("Entretien mené normalement, sans point saillant particulier")

    # --- Faiblesses ---
    faiblesses: list[str] = []
    for pattern, description in _WEAKNESS_INDICATORS:
        matches = len(re.findall(pattern, candidat_text, re.IGNORECASE))
        if matches >= 3:
            faiblesses.append(f"{description} ({matches} occurrences)")
    if len(candidat_text) < 200:
        faiblesses.append("Discours candidat très court — évaluation peu fiable")
    if not faiblesses:
        faiblesses.append("Aucune faiblesse majeure détectée automatiquement")

    # --- Synthèse ---
    avg_score = (pertinence + clarte + coherence + maitrise_technique + soft_skills + argumentation) / 6
    if avg_score >= 7:
        synthese = "Profil prometteur. Le candidat s'exprime clairement et semble maîtriser les sujets abordés."
    elif avg_score >= 5:
        synthese = "Entretien satisfaisant. Le candidat a répondu aux questions de manière correcte sans se démarquer particulièrement."
    else:
        synthese = "Entretien perfectible. Certains axes d'amélioration sont à noter, notamment sur la précision des réponses."

    return EvaluationScores(
        score_pertinence=round(pertinence, 1),
        score_clarte=round(clarte, 1),
        score_coherence=round(coherence, 1),
        score_maitrise_technique=round(maitrise_technique, 1),
        score_soft_skills=round(soft_skills, 1),
        score_argumentation=round(argumentation, 1),
        forces=forces,
        faiblesses=faiblesses,
        synthese=synthese,
    )


def _avg_sentence_len(text: str) -> float:
    """Calcule la longueur moyenne des phrases dans un texte."""
    sentences = re.split(r"[.!?]+", text)
    sentences = [s.strip() for s in sentences if s.strip()]
    if not sentences:
        return 0.0
    total_words = sum(len(s.split()) for s in sentences)
    return total_words / len(sentences)


def _clamp_score(value: float, lo: float = 1.0, hi: float = 10.0) -> float:
    """Contraint un score dans l'intervalle [lo, hi]."""
    return max(lo, min(hi, value))


# ---------------------------------------------------------------------------
# CustomMLEvaluator
# ---------------------------------------------------------------------------

class CustomMLEvaluator:
    """
    Évaluateur NLP/ML pour les transcriptions d'entretien.

    Comportement :
    - Si evaluator_model.pkl est présent → inférence via le modèle entraîné
    - Sinon → fallback heuristique (scores neutres + extraction basique)

    Usage :
        evaluator = CustomMLEvaluator()
        result = await evaluator.evaluate_transcript(transcript)
        # result est un dict avec les 6 scores + forces/faiblesses/synthèse
    """

    def __init__(self) -> None:
        self._model: Any = None
        self._model_loaded: bool = False
        self._vectorizer: Any = None
        self._load_model()

    # ------------------------------------------------------------------
    # Chargement du modèle
    # ------------------------------------------------------------------

    def _load_model(self) -> None:
        """
        Tente de charger le modèle depuis app/models/saved_models/evaluator_model.pkl.

        Si le fichier est absent ou corrompu, self._model reste None
        et le fallback heuristique sera utilisé.

        Ne lève jamais d'exception — log uniquement.
        """
        if not _MODEL_PATH.exists():
            logger.info(
                "Modèle NLP/ML non trouvé à %s. "
                "Le fallback heuristique sera utilisé pour les évaluations.",
                _MODEL_PATH,
            )
            return

        try:
            import joblib

            loaded = joblib.load(str(_MODEL_PATH))
            logger.info("Modèle NLP/ML chargé depuis %s", _MODEL_PATH)

            # Le modèle peut être :
            # - Un objet avec une méthode predict()
            # - Un pipeline sklearn (qui a predict())
            # - Un dict contenant 'model' et 'vectorizer'
            if isinstance(loaded, dict):
                self._model = loaded.get("model") or loaded.get("classifier")
                self._vectorizer = loaded.get("vectorizer") or loaded.get("vect")
                if self._model is None:
                    # Peut-être que le dict lui-même est utilisable ?
                    if hasattr(loaded, "predict"):
                        self._model = loaded
            else:
                self._model = loaded

            # Vérifie que le modèle a bien une méthode predict
            if self._model is not None and hasattr(self._model, "predict"):
                self._model_loaded = True
                logger.info("Modèle NLP/ML prêt pour l'inférence.")
            else:
                logger.warning(
                    "Le fichier .pkl a été chargé mais l'objet n'a pas de méthode predict(). "
                    "Fallback heuristique activé."
                )
                self._model = None
                self._model_loaded = False

        except ImportError:
            logger.warning(
                "joblib n'est pas installé. "
                "Installez-le avec : pip install joblib. "
                "Fallback heuristique activé en attendant."
            )
        except Exception as e:
            logger.error(
                "Erreur lors du chargement du modèle NLP/ML depuis %s : %s. "
                "Fallback heuristique activé.",
                _MODEL_PATH,
                str(e),
            )
            self._model = None
            self._model_loaded = False

    # ------------------------------------------------------------------
    # Inférence
    # ------------------------------------------------------------------

    async def evaluate_transcript(self, transcript: str) -> dict[str, Any]:
        """
        Évalue une transcription d'entretien.

        Étapes :
        1. Sépare les tours de parole agent / candidat
        2. Si modèle chargé → inférence ML
           Sinon → fallback heuristique
        3. Retourne un dict contenant les 6 scores, forces, faiblesses, synthèse

        Args:
            transcript: La transcription complète de l'entretien.

        Returns:
            dict avec les clés : score_pertinence, score_clarte, score_coherence,
            score_maitrise_technique, score_soft_skills, score_argumentation,
            forces, faiblesses, synthese.
        """
        if not transcript or not transcript.strip():
            return EvaluationScores(
                score_pertinence=0.0,
                score_clarte=0.0,
                score_coherence=0.0,
                score_maitrise_technique=0.0,
                score_soft_skills=0.0,
                score_argumentation=0.0,
                forces=[],
                faiblesses=["Transcription vide."],
                synthese="Aucune transcription disponible pour évaluation.",
            ).to_dict()

        # Si le modèle est chargé → inférence ML
        if self._model_loaded and self._model is not None:
            try:
                return await self._model_inference(transcript)
            except Exception as e:
                logger.error(
                    "Inférence ML échouée : %s. Bascule sur le fallback heuristique.",
                    str(e),
                )

        # Fallback heuristique
        return _heuristic_evaluate(transcript).to_dict()

    async def _model_inference(self, transcript: str) -> dict[str, Any]:
        """
        Exécute l'inférence via le modèle ML chargé.

        Le modèle doit accepter un texte (str ou liste de str) et retourner
        un array/list de 6 scores (float), un par dimension.

        Format de sortie attendu :
        - predict([transcript]) → [[pertinence, clarte, coherence, tech, soft, arg]]
        """
        import asyncio

        # Bloquer l'inférence dans un thread pour ne pas bloquer l'event loop
        loop = asyncio.get_running_loop()

        def _predict():
            # Si on a un vectorizer séparé, transformer d'abord
            if self._vectorizer is not None:
                features = self._vectorizer.transform([transcript])
                raw_scores = self._model.predict(features)
            else:
                # Sinon, on suppose que le modèle accepte le texte brut
                raw_scores = self._model.predict([transcript])

            # Normalise : raw_scores peut être un array 2D (1, 6) ou 1D (6,)
            if hasattr(raw_scores, "tolist"):
                scores_list = raw_scores.tolist()
            else:
                scores_list = list(raw_scores)

            # Aplatit si nécessaire
            if scores_list and isinstance(scores_list[0], list):
                scores_list = scores_list[0]

            # S'assure d'avoir 6 scores
            while len(scores_list) < 6:
                scores_list.append(5.0)
            scores_list = scores_list[:6]

            return [float(s) for s in scores_list]

        scores = await loop.run_in_executor(None, _predict)

        # Extraction heuristique des forces/faiblesses (le modèle ne les fournit pas)
        # On utilise le fallback heuristique pour cette partie
        heuristic = _heuristic_evaluate(transcript)

        # Calcule la synthèse basée sur les scores ML
        avg = sum(scores) / 6
        if avg >= 7:
            synthese = (
                f"Profil évalué favorablement par le modèle (moyenne {avg:.1f}/10). "
                "Le candidat démontre de bonnes compétences globales."
            )
        elif avg >= 5:
            synthese = (
                f"Profil dans la moyenne (moyenne {avg:.1f}/10). "
                "Entretien satisfaisant sans point fort marquant."
            )
        else:
            synthese = (
                f"Profil en dessous de la moyenne (moyenne {avg:.1f}/10). "
                "Des axes d'amélioration sont à prévoir."
            )

        return {
            "score_pertinence": scores[0],
            "score_clarte": scores[1],
            "score_coherence": scores[2],
            "score_maitrise_technique": scores[3],
            "score_soft_skills": scores[4],
            "score_argumentation": scores[5],
            "forces": heuristic.forces,
            "faiblesses": heuristic.faiblesses,
            "synthese": synthese,
        }

    @property
    def is_model_loaded(self) -> bool:
        """True si le modèle ML est chargé et prêt, False si fallback heuristique."""
        return self._model_loaded


# ---------------------------------------------------------------------------
# Singleton global (instancié au prewarm)
# ---------------------------------------------------------------------------

_evaluator_instance: Optional[CustomMLEvaluator] = None


def get_evaluator() -> CustomMLEvaluator:
    """
    Retourne l'instance unique de CustomMLEvaluator (singleton).

    L'instanciation est lazy : le modèle est chargé au premier appel.
    Pour le précharger au prewarm(), appeler preload_evaluator().
    """
    global _evaluator_instance
    if _evaluator_instance is None:
        _evaluator_instance = CustomMLEvaluator()
    return _evaluator_instance


def preload_evaluator() -> CustomMLEvaluator:
    """
    Précharge l'évaluateur NLP/ML (appelable depuis le prewarm du worker).

    Force le chargement du modèle .pkl en dehors du chemin critique
    pour éviter la latence au premier appel d'évaluation.
    """
    return get_evaluator()
