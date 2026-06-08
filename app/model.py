"""
CV extraction model wrapper — Qwen2.5-3B-Instruct (GGUF Q4_K_M) via llama-cpp-python.
"""

import json
import logging
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

from llama_cpp import Llama

from app.config import settings
from app.schemas import CvParsedData, ParsedEducation, ParsedExperience

logger = logging.getLogger(__name__)

# ── Prompts ───────────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """\
You are a specialized CV/Resume data extraction engine.
Your only task is to read the CV text provided by the user and return a single \
valid JSON object containing all structured information found in that text.

Strict rules:
- Output ONLY the JSON object. No preamble, no explanation, no markdown fences.
- If a field is absent from the CV, use null for strings and [] for arrays.
- Extract EVERY work experience and EVERY education entry present.
- For dates, use "YYYY-MM" format. If only a year is available, use "YYYY-01".
- For languages, use "LanguageName:LEVEL" where LEVEL is one of: \
NATIVE, FULL_PROFESSIONAL, PROFESSIONAL, LIMITED, ELEMENTARY.
- Skills must be concrete and individual (e.g. "Python", "Docker", "Negotiation"), \
never categories (e.g. "Programming Languages").
- confidence_score is a float in [0.0, 1.0] reflecting how complete and \
unambiguous the information in the CV was.\
"""

_EXTRACTION_TEMPLATE = """\
Extract all structured data from the following CV and return it as a JSON object \
matching this exact schema:

{{
  "detected_headline": "<current job title or professional headline — null if absent>",
  "detected_summary": "<professional summary, objective, or 'About' section — null if absent>",
  "detected_skills": ["<skill>", "..."],
  "detected_languages": ["<Language>:<LEVEL>", "..."],
  "detected_certifications": ["<certification name>", "..."],
  "confidence_score": <0.0-1.0>,
  "experiences": [
    {{
      "company": "<company name>",
      "title": "<job title>",
      "start_date": "<YYYY-MM or null>",
      "end_date": "<YYYY-MM or null — null when is_current is true>",
      "is_current": <true|false>,
      "description": "<full description of responsibilities and achievements>"
    }}
  ],
  "educations": [
    {{
      "institution": "<school or university name>",
      "degree": "<degree type: Bachelor, Master, PhD, BTS, Licence, etc.>",
      "field_of_study": "<major or field — null if absent>",
      "graduation_year": "<YYYY — null if absent>"
    }}
  ]
}}

CV TEXT:
{cv_text}
"""

# ── Date normalisation ────────────────────────────────────────────────────────

_DATE_FORMATS = [
    "%Y-%m",
    "%Y-%m-%d",
    "%m/%Y",
    "%B %Y",
    "%b %Y",
    "%Y",
]

_NULL_DATE_STRINGS = {"null", "none", "present", "current", "today", "now", "ongoing", ""}


def _normalize_date(raw: Optional[str]) -> Optional[str]:
    if not raw or str(raw).strip().lower() in _NULL_DATE_STRINGS:
        return None
    raw = str(raw).strip()
    if re.fullmatch(r"\d{4}-\d{2}", raw):
        return raw
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(raw, fmt).strftime("%Y-%m")
        except ValueError:
            continue
    logger.warning("[DATE] Could not normalise date %r — discarding", raw)
    return None


# ── JSON extraction ───────────────────────────────────────────────────────────

def _extract_json(raw: str) -> dict:
    raw = raw.strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.DOTALL)
    if fence:
        try:
            return json.loads(fence.group(1))
        except json.JSONDecodeError:
            pass
    brace = re.search(r"\{.*\}", raw, re.DOTALL)
    if brace:
        try:
            return json.loads(brace.group())
        except json.JSONDecodeError:
            pass
    raise ValueError(
        f"Model output is not valid JSON. First 300 chars: {raw[:300]!r}"
    )


# ── Singleton model wrapper ───────────────────────────────────────────────────

class CvModelInference:

    _instance: Optional["CvModelInference"] = None
    _llm: Optional[Llama] = None

    @classmethod
    def get_instance(cls) -> "CvModelInference":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    # ── Lifecycle ──────────────────────────────────────────────────────────

    def load(self) -> None:
        model_path: Path = settings.model_path

        logger.info("=" * 60)
        logger.info("[MODEL] Loading model...")
        logger.info("[MODEL] Path     : %s", model_path.resolve())
        logger.info("[MODEL] Exists   : %s", model_path.exists())
        logger.info("[MODEL] Size     : %.1f MB", model_path.stat().st_size / 1_048_576 if model_path.exists() else 0)
        logger.info("[MODEL] Threads  : %d", settings.model_n_threads)
        logger.info("[MODEL] Context  : %d tokens", settings.model_n_ctx)
        logger.info("[MODEL] Max out  : %d tokens", settings.model_max_tokens)
        logger.info("=" * 60)

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model file not found at {model_path}. "
                "Run ./download_model.sh or place the GGUF file in the models/ directory."
            )

        t0 = time.time()
        self._llm = Llama(
            model_path=str(model_path),
            n_ctx=settings.model_n_ctx,
            n_threads=settings.model_n_threads,
            n_gpu_layers=0,
            use_mmap=True,
            use_mlock=False,
            verbose=False,
        )
        elapsed = time.time() - t0
        logger.info("[MODEL] ✅ Model loaded in %.1fs — ready to accept jobs.", elapsed)

    @property
    def is_loaded(self) -> bool:
        return self._llm is not None

    # ── Public inference entrypoint ────────────────────────────────────────

    def parse_cv(self, cv_text: str) -> CvParsedData:
        if not self.is_loaded:
            raise RuntimeError(
                "Model is not loaded. Call CvModelInference.get_instance().load() first."
            )

        # Clean input
        cv_text = cv_text.replace("\x00", "").strip()
        original_len = len(cv_text)

        logger.info("-" * 60)
        logger.info("[PARSE] ▶ Starting CV extraction")
        logger.info("[PARSE] CV text length : %d chars", original_len)
        logger.info("[PARSE] CV preview     : %r…", cv_text[:120])

        # Truncation
        max_input_chars = 8_000
        if len(cv_text) > max_input_chars:
            logger.warning(
                "[PARSE] ⚠ CV truncated from %d → %d chars (context window protection)",
                original_len, max_input_chars,
            )
            cv_text = cv_text[:max_input_chars]

        # Build prompt
        prompt = (
            _EXTRACTION_TEMPLATE
            .replace("{{", "\x00OPEN\x00")
            .replace("}}", "\x00CLOSE\x00")
            .replace("{cv_text}", cv_text)
            .replace("\x00OPEN\x00", "{")
            .replace("\x00CLOSE\x00", "}")
        )
        logger.info("[PARSE] Prompt built — %d chars total", len(prompt))

        # Inference
        logger.info("[PARSE] ⏳ Sending to model — inference running (this takes time on CPU)…")
        t0 = time.time()

        response = self._llm.create_chat_completion(
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user",   "content": prompt},
            ],
            max_tokens=settings.model_max_tokens,
            temperature=settings.model_temperature,
            repeat_penalty=settings.model_repeat_penalty,
            response_format={"type": "json_object"},
        )

        elapsed = time.time() - t0
        logger.info("[PARSE] ✅ Inference complete in %.1fs", elapsed)

        # Parse output
        raw_content: str = response["choices"][0]["message"]["content"]
        logger.info("[PARSE] Raw output length : %d chars", len(raw_content))
        logger.info("[PARSE] Raw output preview: %r…", raw_content[:300])

        logger.info("[PARSE] Parsing JSON output…")
        data = _extract_json(raw_content)
        logger.info("[PARSE] JSON parsed successfully")

        # Build result
        result = self._build_parsed_data(data)

        logger.info("[PARSE] ─── Extraction summary ───────────────────────")
        logger.info("[PARSE] Headline       : %r", result.detected_headline)
        logger.info("[PARSE] Summary        : %s", "present" if result.detected_summary else "absent")
        logger.info("[PARSE] Experiences    : %d entries", len(result.experiences))
        logger.info("[PARSE] Educations     : %d entries", len(result.educations))
        logger.info("[PARSE] Skills         : %d → %s", len(result.detected_skills), result.detected_skills[:5])
        logger.info("[PARSE] Languages      : %d → %s", len(result.detected_languages), result.detected_languages)
        logger.info("[PARSE] Certifications : %d → %s", len(result.detected_certifications), result.detected_certifications)
        logger.info("[PARSE] Confidence     : %.2f", result.confidence_score)
        logger.info("[PARSE] Total time     : %.1fs", elapsed)
        logger.info("[PARSE] ◀ Extraction complete")
        logger.info("-" * 60)

        return result

    # ── Builders ───────────────────────────────────────────────────────────

    def _build_parsed_data(self, data: dict) -> CvParsedData:
        return CvParsedData(
            detected_headline=data.get("detected_headline") or None,
            detected_summary=data.get("detected_summary") or None,
            detected_skills=self._clean_list(data.get("detected_skills", [])),
            detected_languages=self._clean_list(data.get("detected_languages", [])),
            detected_certifications=self._clean_list(data.get("detected_certifications", [])),
            confidence_score=float(data.get("confidence_score") or 0.5),
            experiences=self._build_experiences(data.get("experiences", [])),
            educations=self._build_educations(data.get("educations", [])),
        )

    def _build_experiences(self, raw: list) -> list[ParsedExperience]:
        results = []
        for i, item in enumerate(raw):
            company = (item.get("company") or "").strip()
            title   = (item.get("title") or "").strip()
            if not company or not title:
                logger.warning("[PARSE] Experience #%d skipped — missing company or title: %r", i, item)
                continue
            exp = ParsedExperience(
                company=company,
                title=title,
                start_date=_normalize_date(item.get("start_date")),
                end_date=_normalize_date(item.get("end_date")),
                is_current=bool(item.get("is_current", False)),
                description=(item.get("description") or "").strip() or None,
            )
            logger.info("[PARSE] Experience #%d: %s @ %s (%s → %s)", i, title, company, exp.start_date, exp.end_date or "present")
            results.append(exp)
        return results

    def _build_educations(self, raw: list) -> list[ParsedEducation]:
        results = []
        for i, item in enumerate(raw):
            institution = (item.get("institution") or "").strip()
            if not institution:
                logger.warning("[PARSE] Education #%d skipped — missing institution: %r", i, item)
                continue
            grad_year = item.get("graduation_year")
            if grad_year:
                grad_year = str(grad_year).strip()[:4]
                if not re.fullmatch(r"\d{4}", grad_year):
                    grad_year = None
            edu = ParsedEducation(
                institution=institution,
                degree=(item.get("degree") or "Unknown").strip(),
                field_of_study=(item.get("field_of_study") or "").strip() or None,
                graduation_year=grad_year,
            )
            logger.info("[PARSE] Education  #%d: %s @ %s (%s)", i, edu.degree, institution, grad_year or "?")
            results.append(edu)
        return results

    @staticmethod
    def _clean_list(items: list) -> list[str]:
        seen: set[str] = set()
        result: list[str] = []
        for item in items:
            if not item:
                continue
            clean = str(item).strip()
            if not clean:
                continue
            key = clean.lower()
            if key not in seen:
                seen.add(key)
                result.append(clean)
        return result