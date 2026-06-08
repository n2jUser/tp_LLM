import json
import logging
import google.generativeai as genai
from app.config import settings

# Tes structures exactes sans fioritures
from app.schemas import (
    CvParsedData, 
    ParsedExperience, 
    ParsedEducation
)

logger = logging.getLogger(__name__)

if settings.gemini_api_key:
    genai.configure(api_key=settings.gemini_api_key)

async def parse_cv_with_gemini(cv_text: str) -> CvParsedData:
    """
    Exécute le prompt validé par l'utilisateur via l'API Gemini.
    Retourne un objet CvParsedData pur, conforme à app/schemas.py.
    """
    if not settings.gemini_api_key:
        raise ValueError("La clé GEMINI_API_KEY est absente dans le fichier .env")

    model = genai.GenerativeModel("gemini-2.5-flash-lite")

    # ── TON PROMPT EXACT VALIDÉ ──────────────────────────────────────────────
    prompt = f"""
You are an expert CV parser. Extract all structured information from the following CV text.

IMPORTANT: The CV text may contain anonymized placeholders like PERSON_1, EMAIL_1, PHONE_1.
- Do NOT modify, translate, or remove these placeholders
- If a placeholder appears in a text field, keep it exactly as-is
- Example: "PERSON_1 est ingénieure" must stay "PERSON_1 est ingénieure"

CV TEXT:
{cv_text[:6000]}

Respond ONLY with a valid JSON object following this exact structure:
{{
  "detected_headline": "job title or professional headline if present, else null",
  "detected_summary": "professional summary/objective if present, else null",
  "detected_skills": ["skill1", "skill2"],
  "detected_languages": ["English:FULL_PROFESSIONAL", "French:NATIVE"],
  "detected_certifications": ["AWS Certified Solutions Architect", "PMP"],
  "confidence_score": 0.85,
  "experiences": [
    {{
      "company": "Company Name",
      "title": "Job Title",
      "start_date": "2020-01",
      "end_date": "2022-06",
      "is_current": false,
      "description": "Description of responsibilities and achievements"
    }}
  ],
  "educations": [
    {{
      "institution": "University Name",
      "degree": "Master of Science",
      "field_of_study": "Computer Science",
      "graduation_year": "2019"
    }}
  ]
}}
"""
    # ──────────────────────────────────────────────────────────────────────────

    try:
        logger.info("[GEMINI] Début du parsing avec le prompt validé...")
        
        response = model.generate_content(
            prompt,
            generation_config=genai.types.GenerationConfig(
                response_mime_type="application/json",
                # response_schema=CvParsedData, 
                temperature=0.1,
            ),
        )
        
        data = json.loads(response.text)

        # Re-mapping strict des sous-objets selon tes schémas
        experiences = [
            ParsedExperience(
                company=exp.get("company", ""),
                title=exp.get("title", ""),
                start_date=exp.get("start_date"),
                end_date=exp.get("end_date"),
                is_current=exp.get("is_current", False),
                description=exp.get("description"),
            )
            for exp in data.get("experiences", [])
        ]

        educations = [
            ParsedEducation(
                institution=edu.get("institution", ""),
                degree=edu.get("degree", ""),
                field_of_study=edu.get("field_of_study"),
                graduation_year=edu.get("graduation_year"),
            )
            for edu in data.get("educations", [])
        ]

        return CvParsedData(
            detected_headline=data.get("detected_headline"),
            detected_summary=data.get("detected_summary"),
            detected_skills=data.get("detected_skills", []),
            detected_languages=data.get("detected_languages", []),
            detected_certifications=data.get("detected_certifications", []),
            experiences=experiences,
            educations=educations,
            confidence_score=float(data.get("confidence_score", 0.5)),
        )

    except Exception as e:
        logger.error("AI CV parsing failed: %s", str(e))
        raise RuntimeError(f"AI parsing error: {str(e)}")