"""
Scan automatique des fichiers CV et fiches de poste au démarrage du serveur.

Parcourt ``data/cvs/`` et ``data/job_description/`` pour détecter les
fichiers disponibles sans upload manuel.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger("smartrecrut-autoscan")

_BASE_DIR = Path(__file__).resolve().parent.parent.parent  # Racine du projet


@dataclass
class AutoScanResult:
    """Résultat du scan automatique des dossiers data/."""

    cv_files: List[Path] = field(default_factory=list)
    job_description_files: List[Path] = field(default_factory=list)

    @property
    def cv_count(self) -> int:
        """Nombre de CVs détectés."""
        return len(self.cv_files)

    @property
    def jd_count(self) -> int:
        """Nombre de fiches de poste détectées."""
        return len(self.job_description_files)

    @property
    def cv_names(self) -> List[str]:
        """Noms des fichiers CV détectés."""
        return [p.name for p in self.cv_files]

    @property
    def jd_names(self) -> List[str]:
        """Noms des fichiers de poste détectés."""
        return [p.name for p in self.job_description_files]


# Cache du dernier scan (rafraîchi au startup et à la demande).
_last_scan: Optional[AutoScanResult] = None


def _list_files(directory: str, extensions: set[str]) -> List[Path]:
    """
    Liste les fichiers d'un dossier correspondant aux extensions données.

    Returns:
        Liste triée des chemins trouvés, vide si le dossier est absent.
    """
    scan_dir = _BASE_DIR / directory
    if not scan_dir.exists() or not scan_dir.is_dir():
        logger.debug("Dossier introuvable : %s", scan_dir)
        return []

    result: List[Path] = []
    try:
        for entry in sorted(scan_dir.iterdir()):
            if entry.is_file() and entry.suffix.lower() in extensions:
                result.append(entry)
    except Exception as e:
        logger.error("Erreur lors du scan de %s : %s", scan_dir, str(e))

    return result


def scan_data_directories() -> AutoScanResult:
    """
    Parcourt data/cvs/ et data/job_description/ et retourne les fichiers trouvés.

    CV → extensions .pdf, .txt
    JD → extensions .txt, .pdf, .md
    """
    global _last_scan

    cv_files = _list_files("data/cvs", {".pdf", ".txt"})
    jd_files = _list_files("data/job_description", {".txt", ".pdf", ".md"})

    result = AutoScanResult(cv_files=cv_files, job_description_files=jd_files)

    logger.info(
        "Scan automatique : %d CV(s) trouvé(s), %d fiche(s) de poste trouvée(s).",
        result.cv_count,
        result.jd_count,
    )
    if result.cv_files:
        logger.info("CVs détectés : %s", [p.name for p in result.cv_files])
    if result.jd_names:
        logger.info("Fiches de poste détectées : %s", result.jd_names)

    _last_scan = result
    return result


def get_last_scan() -> Optional[AutoScanResult]:
    """Retourne le dernier résultat de scan (None si jamais scanné)."""
    return _last_scan
