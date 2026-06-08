import logging
import uuid
from datetime import datetime, timezone
from typing import Literal

from fastapi import UploadFile, HTTPException, status
from app.config import settings
from app.model import CvModelInference
from app.schemas import CvParsedData, CvParseDirectResponse, CvParseJobResponse, JobStatus
from app.worker import parse_cv_task
from app.utils.document import validate_file, extract_text_from_file

logger = logging.getLogger(__name__)

class CvService:
    @staticmethod
    async def process_direct(
        file: UploadFile, 
        llm_provider: Literal["local", "gemini"]
    ) -> CvParsedData:
        """Exécute l'extraction synchrone complète du CV."""
        file_bytes = await file.read()
        content_type = file.content_type or ""
        
        validate_file(file_bytes, content_type)
        cv_text = extract_text_from_file(file_bytes, content_type)
        
        if not cv_text.strip():
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Aucun texte extractible dans le fichier.",
            )

        # Stratégie Gemini (Cloud + Anonymisation)
        if llm_provider == "gemini":
            from app.services.anonymizer import anonymize_cv, restore_pii_in_parsed_data
            from app.services.gemini_service import parse_cv_with_gemini

            anonymized_text, pii_map = anonymize_cv(cv_text)
            parsed_data = await parse_cv_with_gemini(anonymized_text)
            return restore_pii_in_parsed_data(parsed_data, pii_map)
        
        # Stratégie Locale (Qwen brut)
        else:
            logger.info("[LOCAL] Demande de traitement direct du texte brut.")
            model = CvModelInference.get_instance()
            
            # Vérification absolue : on regarde si l'attribut contenant le LLM (souvent nommé 'model' ou 'llm') est chargé
            # S'il est absent ou None, on force le chargement dans CE processus précis.
            is_loaded = False
            if hasattr(model, "model") and model.model is not None:
                is_loaded = True
            elif hasattr(model, "llm") and model.llm is not None:  # au cas où ta variable s'appelle llm
                is_loaded = True

            if not is_loaded:
                logger.warning("[LOCAL] Modèle absent de la mémoire du worker HTTP actuel. Chargement forcé immédiat...")
                model.load()
                logger.info("[LOCAL] Chargement forcé réussi.")

            return model.parse_cv(cv_text)

    @staticmethod
    async def create_async_job(
        file: UploadFile, 
        webhook_url: str, 
        llm_provider: Literal["local", "gemini"]
    ) -> CvParseJobResponse:
        """Prépare le texte et pousse la tâche d'extraction dans Celery."""
        file_bytes = await file.read()
        content_type = file.content_type or ""
        
        validate_file(file_bytes, content_type)
        
        try:
            cv_text = extract_text_from_file(file_bytes, content_type)
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Extraction du texte échouée : {exc}",
            )

        if not cv_text.strip():
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Aucun texte extractible dans le fichier.",
            )

        job_id = uuid.uuid4()
        queued_at = datetime.now(timezone.utc)

        parse_cv_task.apply_async(
            kwargs={
                "job_id":       str(job_id),
                "cv_text":      cv_text,
                "webhook_url":  webhook_url,
                "llm_provider": llm_provider,
            },
            task_id=str(job_id),
            queue=settings.celery_queue_name,
        )

        logger.info("Job enfilé — job_id=%s provider=%s", job_id, llm_provider)
        
        return CvParseJobResponse(
            job_id=job_id,
            status=JobStatus.QUEUED,
            queued_at=queued_at,
        )