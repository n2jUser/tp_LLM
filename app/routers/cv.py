from datetime import datetime, timezone
from typing import Literal
from fastapi import APIRouter, Depends, File, Form, UploadFile, Security
from fastapi.security.api_key import APIKeyHeader

from app.config import settings
from app.schemas import CvParseDirectResponse, CvParseJobResponse, JobStatus
from app.services.cv_service import CvService

router = APIRouter(tags=["CV Parsing"])
_API_KEY_HEADER = APIKeyHeader(name="X-API-Key", auto_error=True)

def require_api_key(api_key: str = Security(_API_KEY_HEADER)) -> None:
    if api_key != settings.api_secret_key:
        from fastapi import HTTPException, status
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Clé API invalide ou absente.",
        )

@router.post(
    "/parse",
    response_model=CvParseDirectResponse,
    summary="Parse un CV et retourne le résultat directement",
    dependencies=[Depends(require_api_key)],
)
async def parse_cv_direct(
    file: UploadFile = File(..., description="Fichier PDF ou DOCX"),
    llm_provider: Literal["local", "gemini"] = settings.default_llm_provider,
) -> CvParseDirectResponse:
    processed_at = datetime.now(timezone.utc)
    try:
        # Appel direct au service métier
        parsed_data = await CvService.process_direct(file, llm_provider)
        return CvParseDirectResponse(
            status=JobStatus.SUCCESS,
            data=parsed_data,
            processed_at=processed_at,
        )
    except Exception as exc:
        return CvParseDirectResponse(
            status=JobStatus.FAILED,
            error=str(exc),
            processed_at=processed_at,
        )

@router.post(
    "/jobs/file",
    response_model=CvParseJobResponse,
    status_code=202,
    summary="Soumet un fichier CV pour parsing asynchrone avec webhook",
    dependencies=[Depends(require_api_key)],
)
async def submit_parse_job_file(
    file: UploadFile = File(..., description="Fichier PDF ou DOCX"),
    webhook_url: str = Form(..., description="URL de callback pour recevoir le résultat"),
    llm_provider: Literal["local", "gemini"] = Form(settings.default_llm_provider),
) -> CvParseJobResponse:
    # Délégation complète de la création du job de tâche de fond au service métier
    return await CvService.create_async_job(file, webhook_url, llm_provider)