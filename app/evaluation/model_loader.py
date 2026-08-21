"""
Chargement du modèle NLP/ML depuis un fichier .pkl (ou chemin personnalisé).

Extrait de l'ancien ``app/evaluation/model.py`` : le chargement robuste du
modèle (joblib), la détection du format (dict vs objet predict) et la
gestion du fallback heuristique sont isolés ici pour alléger l'évaluateur.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from app.evaluation.types import MODEL_PATH

logger = logging.getLogger("smartrecrut-ai-agent")


@dataclass
class LoadedModel:
    """Résultat du chargement d'un modèle ML."""

    model: Any = None
    vectorizer: Any = None
    is_loaded: bool = False


def load_model_from_disk(path: Path = MODEL_PATH) -> LoadedModel:
    """
    Tente de charger un modèle depuis un fichier .pkl (joblib).

    Si le fichier est absent ou corrompu, retourne ``LoadedModel()`` (fallback
    heuristique désactivé). Ne lève jamais d'exception.

    Args:
        path: Chemin du fichier .pkl (défaut : ``app/models/saved_models/evaluator_model.pkl``).

    Returns:
        Un ``LoadedModel`` avec ``model``, ``vectorizer`` et ``is_loaded``.
    """
    result = LoadedModel()

    if not path.exists():
        logger.info(
            "Modèle NLP/ML non trouvé à %s. "
            "Le fallback heuristique sera utilisé pour les évaluations.",
            path,
        )
        return result

    try:
        import joblib

        loaded = joblib.load(str(path))
        logger.info("Modèle NLP/ML chargé depuis %s", path)

        # Le modèle peut être :
        # - Un objet avec une méthode predict()
        # - Un pipeline sklearn (qui a predict())
        # - Un dict contenant 'model' et 'vectorizer'
        if isinstance(loaded, dict):
            result.model = loaded.get("model") or loaded.get("classifier")
            result.vectorizer = loaded.get("vectorizer") or loaded.get("vect")
            if result.model is None:
                # Peut-être que le dict lui-même est utilisable ?
                if hasattr(loaded, "predict"):
                    result.model = loaded
        else:
            result.model = loaded

        # Vérifie que le modèle a bien une méthode predict
        if result.model is not None and hasattr(result.model, "predict"):
            result.is_loaded = True
            logger.info("Modèle NLP/ML prêt pour l'inférence.")
        else:
            logger.warning(
                "Le fichier .pkl a été chargé mais l'objet n'a pas de méthode predict(). "
                "Fallback heuristique activé."
            )
            result.model = None
            result.vectorizer = None
            result.is_loaded = False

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
            path,
            str(e),
        )
        result.model = None
        result.vectorizer = None
        result.is_loaded = False

    return result


__all__ = ["LoadedModel", "load_model_from_disk"]
