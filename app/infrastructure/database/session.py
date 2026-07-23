"""
Couche d'accès à la base de données — délègue à la configuration Motor.

Ce module conserve la même interface publique (get_db) pour éviter de casser
les imports existants dans l'API, les agents et le pipeline.
"""
from app.config.database import get_db  # noqa: F401
