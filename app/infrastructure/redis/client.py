# Point d'accès technique au client Redis
from __future__ import annotations

import os
import logging

# NOTE IDE (Pylance) :
# Pylance peut afficher “reportMissingImports” sur `redis.asyncio` même si le package
# `redis` est bien installé et fonctionnel à l’exécution (souvent un souci de venv
# sélectionné / analyse statique sans stubs).
#
# Le worker Python utilise ce module à l’exécution (donc à confirmer avec runtime),
# mais l’objectif ici reste de garder une implémentation compatible async.
from redis.asyncio import Redis

# Logger dédié pour suivre facilement les problèmes Redis dans les logs du worker.
logger = logging.getLogger("smartrecrut-ai-agent")

# Valeur par défaut utilisée si REDIS_URL n'est pas fournie.
# On suppose que, dans Docker, le service s’appelle "redis" (host resolvable via docker-compose).
_DEFAULT_REDIS_URL = "redis://redis:6379/0"


def get_redis_url() -> str:
    """
    Récupère l’URL Redis depuis les variables d’environnement.

    Pourquoi c’est important :
    - en dev/test, tu peux pointer vers ton Redis local
    - en prod/docker, tu laisses la valeur par défaut (redis://redis:6379/0)
    """
    return os.getenv("REDIS_URL", _DEFAULT_REDIS_URL)


def build_redis_client() -> Redis:
    """
    Fabrique et retourne un client Redis asynchrone.

    - On utilise redis.asyncio pour éviter de bloquer l'agent (latence).
    - Ici on ne “connecte” pas explicitement : la connexion est gérée lors des opérations async.
    - Le code d’appel (dans app/main.py) gère les try/except pour fallback si Redis est KO.
    """
    redis_url = get_redis_url()

    # decode_responses=True => on récupère des str directement (pas des bytes)
    # ce qui simplifie le JSON et évite des conversions inutiles.
    return Redis.from_url(redis_url, decode_responses=True)
