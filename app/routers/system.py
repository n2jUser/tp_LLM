import uuid
from fastapi import APIRouter, Depends, HTTPException, status
from celery.result import AsyncResult

from app.schemas import JobStatus, CvParseDirectResponse
from app.worker import celery_app
from app.routers.cv import require_api_key

router = APIRouter(tags=["System & Monitoring"])

@router.get(
    "/jobs/{job_id}",
    summary="Récupère le statut et le résultat complet d'un job",
    dependencies=[Depends(require_api_key)],
)
def get_job_status(job_id: uuid.UUID) -> dict:
    result = AsyncResult(str(job_id), app=celery_app)

    state_map = {
        "PENDING": JobStatus.QUEUED,
        "STARTED": JobStatus.PROCESSING,
        "SUCCESS": JobStatus.SUCCESS,
        "FAILURE": JobStatus.FAILED,
        "REVOKED": JobStatus.FAILED,
    }

    current_state = state_map.get(result.state, JobStatus.PROCESSING)
    
    response: dict = {
        "job_id": job_id,
        "status": current_state,
        "data": None,
        "error": None,
        "processed_at": None
    }

    # Si le job a réussi, on extrait les données du LLM et la date de traitement
    if result.state == "SUCCESS" and isinstance(result.result, dict):
        response["data"] = result.result.get("data")
        response["processed_at"] = result.result.get("processed_at")
        
    elif result.state == "FAILURE":
        response["error"] = str(result.info)
        response["processed_at"] = datetime.now(timezone.utc).isoformat() # Optionnel en cas d'erreur

    return response

@router.get("/health", summary="Liveness probe")
def health() -> dict:
    return {"status": "ok"}