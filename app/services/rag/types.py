"""
Types de données du service RAG Few-Shot.

Extraits de l'ancien ``app/services/eval_rag_service.py`` : cas étalonné et
contexte RAG d'une question, avec le formatage Few-Shot injecté dans le
prompt du LLM.
"""

from __future__ import annotations

from dataclasses import dataclass, field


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
