import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI

from app.config import settings
from app.routers import cv, system
from app.model import CvModelInference

logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Code exécuté AU DÉMARRAGE
    if settings.default_llm_provider == "local":
        logger.info("[STARTUP] Le provider par défaut est 'local'. Pré-chargement du modèle GGUF...")
        try:
            model = CvModelInference.get_instance()
            model.load()
            logger.info("[STARTUP] Modèle GGUF chargé avec succès en mémoire. API Prête !")
        except Exception as e:
            logger.error("[STARTUP] Échec critique du chargement du modèle au démarrage : %s", e)
    else:
        logger.info("[STARTUP] Le provider par défaut est 'gemini'. Chargement local ignoré.")
        
    yield
    logger.info("[SHUTDOWN] Fermeture de l'application...")


app = FastAPI(
    title="CV Parser",
    description="Extraction distribuée de CV (Local / Gemini Cloud)",
    version="2.0.0",
    docs_url="/docs",
    redoc_url=None,
    lifespan=lifespan 
)

app.include_router(cv.router)
app.include_router(system.router)