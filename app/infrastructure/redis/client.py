"""
Point d'accès technique au client Redis asynchrone.
"""

from __future__ import annotations

import logging
import os

from redis.asyncio import Redis

logger = logging.getLogger("smartrecrut-ai-agent")

# Valeur par défaut utilisée si REDIS_URL n'est pas fournie.
# Dans Docker, le service s'appelle "redis" (host résolu via docker-compose).
_DEFAULT_REDIS_URL = "redis://redis:6379/0"


def get_redis_url() -> str:
    """
    Récupère l'URL Redis depuis la variable d'environnement ``REDIS_URL``.

    Returns:
        L'URL de connexion Redis, avec une valeur par défaut Docker.
    """
    return os.getenv("REDIS_URL", _DEFAULT_REDIS_URL)


def build_redis_client() -> Redis:
    """
    Fabrique et retourne un client Redis asynchrone.

    La connexion n'est pas établie ici : elle est gérée lors des opérations
    asynchrones. Les paramètres sont configurés pour la robustesse (keepalive,
    timeouts, retry, healthcheck).
    """
    redis_url = get_redis_url()

    return Redis.from_url(
        redis_url,
        decode_responses=True,
        socket_keepalive=True,
        socket_connect_timeout=5,
        socket_timeout=10,
        retry_on_timeout=True,
        health_check_interval=30,
        max_connections=20,
    )
