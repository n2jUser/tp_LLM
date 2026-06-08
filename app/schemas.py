import uuid
from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, HttpUrl


class JobStatus(str, Enum):
    QUEUED     = "queued"
    PROCESSING = "processing"
    SUCCESS    = "success"
    FAILED     = "failed"


class ParsedExperience(BaseModel):
    company:     str
    title:       str
    start_date:  Optional[str] = None
    end_date:    Optional[str] = None
    is_current:  bool = False
    description: Optional[str] = None


class ParsedEducation(BaseModel):
    institution:     str
    degree:          str
    field_of_study:  Optional[str] = None
    graduation_year: Optional[str] = None


class CvParsedData(BaseModel):
    detected_headline:       Optional[str] = None
    detected_summary:        Optional[str] = None
    detected_skills:         list[str] = Field(default_factory=list)
    detected_languages:      list[str] = Field(default_factory=list)
    detected_certifications: list[str] = Field(default_factory=list)
    confidence_score:        float = Field(ge=0.0, le=1.0, default=0.5)
    experiences:             list[ParsedExperience] = Field(default_factory=list)
    educations:              list[ParsedEducation]  = Field(default_factory=list)


# ── Réponse job soumis ────────────────────────────────────────────────────────

class CvParseJobResponse(BaseModel):
    job_id:    uuid.UUID
    status:    JobStatus
    queued_at: datetime


# ── Payload webhook ───────────────────────────────────────────────────────────

class WebhookPayload(BaseModel):
    job_id:       uuid.UUID
    status:       JobStatus
    data:         Optional[CvParsedData] = None
    error:        Optional[str] = None
    processed_at: datetime


# ── Réponse directe ───────────────────────────────────────────────────────────

class CvParseDirectResponse(BaseModel):
    status:       JobStatus
    data:         Optional[CvParsedData] = None
    error:        Optional[str] = None
    processed_at: datetime