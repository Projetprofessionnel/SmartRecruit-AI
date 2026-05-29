import os
from typing import AsyncIterator
from contextlib import asynccontextmanager

from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker

# Importation de la base et des modèles pour la création automatique
from app.infrastructure.database.models.base import Base
from app.infrastructure.database.models.candidat import Candidat
from app.infrastructure.database.models.evaluation import Evaluation

# NOTE : On s'appuie sur la variable d'environnement DATABASE_URL définie dans le .env.
# Exemple (docker-compose) : postgresql+asyncpg://user:pass@postgres:5432/dbname
#
# Si la variable n'existe pas, on lève une erreur tôt (sinon le worker serait difficile à diagnostiquer).
DATABASE_URL = os.getenv("DATABASE_URL")
if not DATABASE_URL:
    raise RuntimeError("DATABASE_URL manquant dans les variables d'environnement.")


# Engine SQLAlchemy async.
# pool_size et max_overflow aident à gérer la montée en charge
engine = create_async_engine(
    DATABASE_URL, 
    echo=True, # Activez echo=True pour voir les logs de création des tables dans la console
    pool_pre_ping=True,
    pool_size=10,
    max_overflow=20
)

# Factory de sessions.
# Pylance peut se plaindre du type attendu pour `bind` (Engine vs AsyncEngine) alors que
# SQLAlchemy gère bien l'usage async. On cast/ignore pour stabiliser le typing statique.
AsyncSessionLocal = sessionmaker(bind=engine, class_=AsyncSession, expire_on_commit=False)  # type: ignore[arg-type]


@asynccontextmanager
async def get_session() -> AsyncIterator[AsyncSession]:
    """
    Async context manager utilitaire pour obtenir une session DB async.

    Note :
    - Corrige le typing Pylance pour supporter `async with get_session() as session:`.
    """
    async with AsyncSessionLocal() as session:  # type: ignore[attr-defined]
        yield session
