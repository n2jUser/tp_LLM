import logging
import re
from dataclasses import dataclass, field
from typing import Optional
from app.schemas import CvParseDirectResponse # Utilise tes schémas locaux

logger = logging.getLogger(__name__)

_nlp_fr = None
_nlp_en = None

def _get_nlp_fr():
    global _nlp_fr
    if _nlp_fr is None:
        try:
            import spacy
            _nlp_fr = spacy.load("fr_core_news_lg")
            logger.info("[ANONYMIZER] spaCy fr_core_news_lg loaded.")
        except OSError:
            logger.warning("[ANONYMIZER] fr_core_news_lg not found.")
            _nlp_fr = False
    return _nlp_fr if _nlp_fr else None

def _get_nlp_en():
    global _nlp_en
    if _nlp_en is None:
        try:
            import spacy
            _nlp_en = spacy.load("en_core_web_lg")
            logger.info("[ANONYMIZER] spaCy en_core_web_lg loaded.")
        except OSError:
            logger.warning("[ANONYMIZER] en_core_web_lg not found.")
            _nlp_en = False
    return _nlp_en if _nlp_en else None

_RE_EMAIL = re.compile(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}", re.IGNORECASE)
_RE_PHONE = re.compile(r"(?:\+\d{1,3}[\s.\-]?)?(?:\(?\d{1,4}\)?[\s.\-]?)(?:\d{2}[\s.\-]?){3,5}\d{2}")
_RE_SOCIAL = re.compile(r"(?:https?://)?(?:www\.)?(?:linkedin\.com/in/|github\.com/|twitter\.com/|gitlab\.com/)[\w\-./]+", re.IGNORECASE)
_RE_URL = re.compile(r"https?://[^\s,;\"'<>\[\](){}]+", re.IGNORECASE)
_RE_DOB = re.compile(r"((?:né(?:e)?\s+le\s+|born\s+(?:on\s+)?)[\d\w\s,]+|(?:date\s+(?:de\s+)?naissance\s*:?\s*)[\d/\-.]+(?:date\s+of\s+birth\s*:?\s*)[\d/\-.]+|\b\d{1,2}[/\-.]\d{1,2}[/\-.]\d{4}\b|\b\d{4}[/\-.]\d{1,2}[/\-.]\d{1,2}\b)", re.IGNORECASE)
_RE_ADDRESS = re.compile(r"\b\d{1,4}\s+(?:rue|avenue|av\.|boulevard|bd\.|allée|impasse|chemin|place|route|voie|street|road|lane|drive|way)\s+[\w\s'\-]{3,40}(?:,\s*\d{5}\s+\w+)?", re.IGNORECASE)

def _apply_regex(text: str, pii_map: dict) -> tuple[str, dict]:
    counters = {"EMAIL": 0, "PHONE": 0, "SOCIAL": 0, "URL": 0, "DOB": 0, "ADDRESS": 0}
    def _replace(match: re.Match, prefix: str) -> str:
        original = match.group(0)
        if original.startswith(prefix): return original
        counters[prefix] += 1
        placeholder = f"{prefix}_{counters[prefix]}"
        pii_map[placeholder] = original
        return placeholder

    text = _RE_DOB.sub(lambda m: _replace(m, "DOB"), text)
    text = _RE_ADDRESS.sub(lambda m: _replace(m, "ADDRESS"), text)
    text = _RE_EMAIL.sub(lambda m: _replace(m, "EMAIL"), text)
    text = _RE_SOCIAL.sub(lambda m: _replace(m, "SOCIAL"), text)
    text = _RE_URL.sub(lambda m: _replace(m, "URL"), text)
    text = _RE_PHONE.sub(lambda m: _replace(m, "PHONE"), text)
    return text, counters

def _apply_spacy(text: str, pii_map: dict, person_counter: list) -> str:
    nlp_fr, nlp_en = _get_nlp_fr(), _get_nlp_en()
    if not nlp_fr and not nlp_en: return text
    persons_to_replace = []
    for nlp, lang in [(nlp_fr, "FR"), (nlp_en, "EN")]:
        if not nlp: continue
        try:
            doc = nlp(text[:10000])
            for ent in doc.ents:
                if ent.label_ == "PER" and len(ent.text.strip()) > 2:
                    if not _is_false_positive_person(ent.text):
                        persons_to_replace.append(ent.text.strip())
        except Exception as e:
            logger.warning("[ANONYMIZER] spaCy %s error: %s", lang, e)

    seen = set()
    unique_persons = [p for p in persons_to_replace if not (p.lower() in seen or seen.add(p.lower()))]
    unique_persons.sort(key=len, reverse=True)

    for person in unique_persons:
        if person in text:
            person_counter[0] += 1
            placeholder = f"PERSON_{person_counter[0]}"
            pii_map[placeholder] = person
            text = text.replace(person, placeholder)
    return text

def _is_false_positive_person(name: str) -> bool:
    return name.lower().strip() in {
        "python", "java", "scala", "kotlin", "swift", "golang", "go", "rust", "ruby", "php", "typescript", "javascript", "html", "css",
        "react", "angular", "vue", "next", "django", "fastapi", "docker", "kubernetes", "linux", "aws", "gcp", "azure", "postgresql", "mysql", "mongodb",
        "bachelor", "master", "licence", "ingénieur", "engineer", "senior", "junior", "lead", "developer", "développeur",
        "janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre", "novembre", "décembre",
        "january", "february", "march", "april", "june", "july", "august", "september", "october", "november", "december"
    }

def anonymize_cv(text: str) -> tuple[str, dict[str, str]]:
    if not text or not text.strip(): return text, {}
    pii_map = {}
    person_counter = [0]
    text, _ = _apply_regex(text, pii_map)
    text = _apply_spacy(text, pii_map, person_counter)
    return text, pii_map

def restore_pii_in_parsed_data(parsed_data, pii_map: dict[str, str]):
    if not pii_map or not parsed_data: return parsed_data

    def _restore(text: Optional[str]) -> Optional[str]:
        if not text: return text
        for placeholder, original in pii_map.items():
            text = text.replace(placeholder, original)
        return text

    if hasattr(parsed_data, "detected_summary") and parsed_data.detected_summary:
        parsed_data.detected_summary = _restore(parsed_data.detected_summary)
    if hasattr(parsed_data, "detected_headline") and parsed_data.detected_headline:
        parsed_data.detected_headline = _restore(parsed_data.detected_headline)
    
    if hasattr(parsed_data, "detected_skills") and parsed_data.detected_skills:
        parsed_data.detected_skills = [_restore(s) for s in parsed_data.detected_skills]
    if hasattr(parsed_data, "detected_languages") and parsed_data.detected_languages:
        parsed_data.detected_languages = [_restore(l) for l in parsed_data.detected_languages]
    if hasattr(parsed_data, "detected_certifications") and parsed_data.detected_certifications:
        parsed_data.detected_certifications = [_restore(c) for c in parsed_data.detected_certifications]

    if hasattr(parsed_data, "experiences") and parsed_data.experiences:
        for exp in parsed_data.experiences:
            if exp.description:
                exp.description = _restore(exp.description)

    return parsed_data