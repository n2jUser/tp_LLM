import logging
import uuid
from datetime import datetime, timezone

from celery import Celery
from celery.signals import worker_process_init

from app.config import settings
from app.model import CvModelInference
from app.schemas import JobStatus, WebhookPayload
from app.webhook import dispatch_webhook
from app.services.gemini_service import parse_cv_with_gemini
from app.services.anonymizer import anonymize_cv, restore_pii_in_parsed_data
import asyncio
from datetime import datetime, timezone

# Imports sécurisés pour éviter les collisions de variables locales
import app.schemas as app_schemas
from app.model import CvModelInference
from app.webhook import dispatch_webhook
from app.services.anonymizer import anonymize_cv, restore_pii_in_parsed_data


logger = logging.getLogger(__name__)

# ── Celery ────────────────────────────────────────────────────────────────────

celery_app = Celery(
    "cv_parser",
    broker=settings.redis_url,
    backend=settings.redis_url,
)

celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    result_expires=3600,
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    task_track_started=True,
    worker_prefetch_multiplier=1,
    task_default_queue=settings.celery_queue_name,
    task_soft_time_limit=600,
    task_time_limit=660,
)


# ── Chargement du modèle au démarrage ─────────────────────────────────────────

@worker_process_init.connect
def on_worker_ready(**_kwargs) -> None:
    logger.info("Worker prêt — chargement du modèle LLM…")
    try:
        CvModelInference.get_instance().load()
        logger.info("Modèle chargé. Worker en attente de jobs.")
    except Exception as exc:
        logger.critical("Impossible de charger le modèle : %s — arrêt.", exc)
        raise SystemExit(1) from exc


# ── Task ──────────────────────────────────────────────────────────────────────

@celery_app.task(
    bind=True,
    name="cv_parser.parse_cv",
    max_retries=0,
    acks_late=True,
    track_started=True,
)
def parse_cv_task(
    self,
    job_id: str,
    cv_text: str,
    webhook_url: str,
    llm_provider: str = "local",
) -> dict:

    logger.info("Démarrage job %s avec le provider %s", job_id, llm_provider)
    processed_at = datetime.now(timezone.utc)

    parsed_data = None
    error_message: str | None = None

    try:
        # Si c'est Gemini, on anonymise obligatoirement avant l'envoi
        if llm_provider == "gemini":
            # 1. Anonymisation locale du texte via tes regex et spaCy
            anonymized_text, pii_map = anonymize_cv(cv_text)

            # 2. Inférence LLM distante
            from app.services.gemini_service import parse_cv_with_gemini
            parsed_data = asyncio.run(parse_cv_with_gemini(anonymized_text))

            # 3. Restauration des PII
            parsed_data = restore_pii_in_parsed_data(parsed_data, pii_map)
            
        # Si c'est local (ou autre), on envoie le texte brut sans aucune anonymisation
        else:
            logger.info("[LOCAL] Traitement du CV brut (sans anonymisation)...")
            model = CvModelInference.get_instance()
            parsed_data = model.parse_cv(cv_text) # <-- On passe cv_text direct au lieu de anonymized_text

        job_status = app_schemas.JobStatus.SUCCESS
        logger.info("Job %s terminé avec succès.", job_id)

        return {
            "data": parsed_data.model_dump() if hasattr(parsed_data, "model_dump") else parsed_data,
            "processed_at": datetime.now(timezone.utc).isoformat()
        }
        
    except Exception as exc:
        job_status = app_schemas.JobStatus.FAILED
        error_message = str(exc)
        logger.error("Job %s échoué : %s", job_id, error_message)

    # 4. Construction du Payload Webhook selon ton schéma strict
    payload = app_schemas.WebhookPayload(
        job_id=uuid.UUID(job_id),
        status=job_status,
        data=parsed_data,
        error=error_message,
        processed_at=processed_at,
    )

    # 5. Expédition finale
    delivered = dispatch_webhook(webhook_url, payload)
    if not delivered:
        logger.error("Webhook définitivement échoué — job=%s", job_id)

    return {"job_id": job_id, "status": job_status.value, "webhook_delivered": delivered}

