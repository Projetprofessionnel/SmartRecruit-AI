"""
Point d'entrée pour le serveur de jetons LiveKit et l'interface Web.
"""

import os
from pathlib import Path
import logging
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from livekit.api import AccessToken
from livekit.api.access_token import VideoGrants

logger = logging.getLogger("livekit-token-server")

app = FastAPI(
    title="LiveKit Token Server & Web Interface",
    description="Generates LiveKit Access Tokens and serves a static web client.",
    version="1.0.0",
)

# Configure CORS to allow the frontend to make requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Environment Variables ---
LIVEKIT_API_KEY = os.getenv("LIVEKIT_API_KEY")
LIVEKIT_API_SECRET = os.getenv("LIVEKIT_API_SECRET")
LIVEKIT_URL = os.getenv("LIVEKIT_URL")

if not LIVEKIT_API_KEY or not LIVEKIT_API_SECRET or not LIVEKIT_URL:
    logger.error("Missing LiveKit environment variables.")

# --- Token Generation Endpoint ---
@app.get("/token", summary="Generate a LiveKit Access Token")
async def generate_token(
    participant_name: str = Query(..., description="Name of the participant"),
    room_name: str = Query(..., description="Name of the LiveKit room"),
    identity: Optional[str] = Query(None, description="Optional unique identity for the participant"),
):
    if not LIVEKIT_API_KEY or not LIVEKIT_API_SECRET or not LIVEKIT_URL:
        raise HTTPException(status_code=500, detail="LiveKit server configuration is missing.")

    effective_identity = identity if identity else participant_name

    token = (
        AccessToken(LIVEKIT_API_KEY, LIVEKIT_API_SECRET)
        .with_identity(effective_identity)
        .with_name(participant_name)
        .with_grants(
            VideoGrants(
                room_join=True,
                room=room_name,
                can_publish=True,
                can_subscribe=True,
            )
        )
    )

    jwt_token = token.to_jwt()
    logger.info(f"Generated token for participant '{participant_name}' in room '{room_name}'")
    return {"token": jwt_token, "livekit_url": LIVEKIT_URL}

# --- Static Files Serving ---
# On calcule le chemin absolu vers app/static depuis entrypoints/
BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "app" / "static"

# On s'assure que le dossier existe pour éviter le crash de StaticFiles
STATIC_DIR.mkdir(parents=True, exist_ok=True)

# Montage des fichiers statiques. html=True cherchera index.html à la racine /
app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")