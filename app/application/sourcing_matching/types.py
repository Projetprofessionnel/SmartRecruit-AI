"""
Types applicatifs partagés par le pipeline sourcing/matching.

Ce module définit les structures de données échangées entre les étapes de
sourcing et de matching sémantique. Les types sont volontairement légers
(dataclasses immuables) afin de rester indépendants des couches de
persistance (MongoDB, ChromaDB) et de l'agent de matching.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class MatchedCandidateResult:
    """
    Résultat d'un matching sémantique pour un candidat shortlisté.

    Les instances sont immuables (``frozen=True``) : elles sont créées une
    seule fois par le pipeline et jamais modifiées par la suite.

    Attributes:
        candidat_id: Identifiant MongoDB du candidat (lorsqu'il est connu),
            sinon identifiant ChromaDB de repli.
        nom: Nom complet du candidat, ou ``None`` s'il est inconnu.
        email: Adresse email du candidat, ou ``None`` si elle est inconnue.
        cv_url: URL du CV d'origine, ou ``None`` si elle est absente.
        score_cosinus: Score hybride final du matching, borné dans [0.0 – 1.0].
    """

    candidat_id: Optional[str]
    nom: Optional[str]
    email: Optional[str]
    cv_url: Optional[str]
    score_cosinus: float
