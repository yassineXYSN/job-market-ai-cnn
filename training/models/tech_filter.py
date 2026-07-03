"""
models/tech_filter.py - Tech-industry dataset cleaning utilities

This module keeps records that belong to the tech industry, removes generic
soft/admin noise from their skill lists, and provides conservative inference
rules for rows with missing/unknown industries.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from normalizer import normalize_skill


def _normalize_label(value: str) -> str:
    text = str(value or "").strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text


def _title_text(record: dict) -> str:
    title = " ".join(
        str(record.get(key, "") or "")
        for key in ("profile_raw", "profile")
    )
    return _normalize_label(title).replace("_", " ")


@dataclass(slots=True)
class ESCOReference:
    skill_terms: set[str] = field(default_factory=set)
    occupation_terms: set[str] = field(default_factory=set)
    source_path: Optional[str] = None

    @property
    def loaded(self) -> bool:
        return bool(self.skill_terms or self.occupation_terms)

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "ESCOReference":
        candidates: list[Path] = []
        if path is not None:
            candidates.append(Path(path))
        else:
            candidates.extend(
                Path(p)
                for p in (
                    "data/reference/esco_tech_reference.json",
                    "data/reference/esco_reference.json",
                    "data/reference/esco_cache.json",
                )
            )

        for candidate in candidates:
            if candidate.exists():
                return cls._from_json(candidate)
        return cls()

    @classmethod
    def _from_json(cls, path: Path) -> "ESCOReference":
        payload = json.loads(path.read_text(encoding="utf-8"))
        skills = set()
        occupations = set()

        for key in (
            "skills",
            "tech_skills",
            "competences",
            "knowledge",
            "knowledge_skills_competences",
        ):
            skills.update(_extract_reference_terms(payload.get(key)))

        for key in ("occupations", "tech_occupations"):
            occupations.update(_extract_reference_terms(payload.get(key)))

        return cls(
            skill_terms={_normalize_label(term) for term in skills if term},
            occupation_terms={_normalize_label(term) for term in occupations if term},
            source_path=str(path),
        )


def _extract_reference_terms(obj) -> set[str]:
    if obj is None:
        return set()
    if isinstance(obj, str):
        return {obj}
    if isinstance(obj, list):
        terms: set[str] = set()
        for item in obj:
            terms.update(_extract_reference_terms(item))
        return terms
    if isinstance(obj, dict):
        terms: set[str] = set()
        for key in ("preferredLabel", "preferred_label", "label", "name", "title"):
            val = obj.get(key)
            if isinstance(val, str) and val.strip():
                terms.add(val)
        for key in ("altLabels", "alt_labels", "aliases", "alternative_labels"):
            val = obj.get(key)
            if isinstance(val, str) and val.strip():
                terms.add(val)
            elif isinstance(val, list):
                terms.update(str(item) for item in val if str(item).strip())
        return terms
    return set()


EXPLICIT_TECH_INDUSTRIES = {
    "technology",
    "software_development",
    "technology_information_and_internet",
    "technology_information_and_media",
    "telecommunications",
    "information_services",
    "information_technology_services",
    "computer_and_network_security",
    "semiconductor_manufacturing",
    "computers_and_electronics_manufacturing",
    "computer_hardware_manufacturing",
    "it_system_custom_software_development",
    "internet_marketplace_platforms",
    "computer_games",
    "computer_networking_products",
    "internet_news",
    "internet_publishing",
    "data_security_software_products",
    "computer_hardware",
    "computer_networking",
    "social_networking_platforms",
    "space_research_and_technology",
    "nanotechnology_research",
    "renewable_energy_semiconductor_manufacturing",
    "climate_technology_product_manufacturing",
    "semiconductors",
}

CONDITIONAL_TECH_INDUSTRIES = {
    "biotechnology_research",
    "biotechnology",
}

UNKNOWN_INDUSTRY_VALUES = {"", "unknown", "not_specified", "none", "n_a", "na"}

TECH_PROFILE_GROUPS = {"software", "data_ai", "product", "design"}

TECH_TITLE_PATTERNS = [
    re.compile(pattern, re.I)
    for pattern in (
        r"\bsoftware\b",
        r"\bdeveloper\b",
        r"\bdevops\b",
        r"\bsite reliability\b|\bsre\b",
        r"\bcloud\b",
        r"\bbackend\b",
        r"\bfront[\s_-]?end\b",
        r"\bfull[\s_-]?stack\b",
        r"\bmobile\b|\bandroid\b|\bios\b",
        r"\bmachine learning\b|\bml\b|\bartificial intelligence\b|\bai\b|\bnlp\b|\bcomputer vision\b",
        r"\bdata\b.*\b(engineer|scientist|analyst|architect|developer)\b",
        r"\banalytics\b.*\b(engineer|analyst|architect)\b",
        r"\bbusiness intelligence\b|\bbi developer\b|\bbi analyst\b",
        r"\bsecurity\b.*\b(engineer|analyst|architect|specialist)\b",
        r"\bcyber\b|\binfosec\b",
        r"\b(network|systems?|platform|database)\b.*\b(engineer|administrator|admin|architect|analyst|specialist)\b",
        r"\bqa\b|\bquality assurance\b|\btest automation\b",
        r"\bsolutions?\b.*\b(engineer|architect|consultant)\b",
        r"\btechnical support\b|\bit support\b|\bhelp ?desk\b|\bsupport engineer\b",
        r"\bproduct manager\b|\bproduct owner\b",
        r"\bux designer\b|\bui designer\b|\bui ux\b|\buser experience\b",
    )
]

NEGATIVE_UNKNOWN_TITLE_PATTERNS = [
    re.compile(pattern, re.I)
    for pattern in (
        r"\bnurse\b|\bphysician\b|\bmedical\b|\bclinical\b|\btherap",
        r"\bteacher\b|\bprofessor\b|\btutor\b",
        r"\bretail\b|\bwarehouse\b|\bmerchand",
        r"\bconstruction\b|\bcivil\b|\bstructural\b|\bmechanical\b|\belectrical\b|\bmanufacturing\b",
        r"\blegal\b|\battorney\b|\bparalegal\b",
        r"\bchef\b|\bcook\b|\brestaurant\b",
        r"\baccountant\b|\bbookkeeper\b|\bpayroll\b",
        r"\bsocial worker\b|\bcaregiver\b|\boccupational\b",
    )
]

HARD_NOISE_SKILLS = {
    "accuracy",
    "adaptability",
    "agile",
    "analytical_skills",
    "attention_to_detail",
    "collaboration",
    "communication",
    "communication_skills",
    "confidentiality",
    "critical_thinking",
    "customer_service",
    "customer_service_skills",
    "detail_oriented",
    "empathy",
    "excellent_communication",
    "flexibility",
    "high_school_diploma",
    "initiative",
    "interpersonal_skills",
    "leadership",
    "multitasking",
    "microsoft_office",
    "microsoft_office_suite",
    "organizational_skills",
    "patient_care",
    "presentation_skills",
    "problem_solving",
    "problemsolving",
    "professionalism",
    "project_management",
    "resilience",
    "scrum",
    "stress_management",
    "teamwork",
    "time_management",
    "training",
    "verbal_communication",
    "written_communication",
}

HARD_NOISE_PATTERNS = [
    re.compile(pattern, re.I)
    for pattern in (
        r"customer_service",
        r"microsoft_office",
        r"attention_to_detail",
        r"time_management",
        r"organizational",
        r"interpersonal",
        r"communication_skills",
        r"written_communication",
        r"verbal_communication",
        r"problem_solving",
        r"problemsolving",
        r"multitasking",
        r"collaboration",
        r"teamwork",
        r"leadership",
        r"presentation_skills",
        r"service_mentality",
        r"sense_of_urgency",
        r"bachelors_degree",
        r"masters_degree",
        r"doctorate_degree",
        r"phd",
        r"degree$",
        r"high_school",
        r"bs_ba",
    )
]

TECH_SIGNAL_SKILLS = {
    "airflow",
    "amplitude",
    "angular",
    "api",
    "aws",
    "azure",
    "bash",
    "bert",
    "bigquery",
    "business_intelligence",
    "ci_cd",
    "computer_vision",
    "confluence",
    "css",
    "cybersecurity",
    "data_analysis",
    "data_engineering",
    "data_modeling",
    "data_visualization",
    "databricks",
    "database_administration",
    "dbt",
    "deep_learning",
    "devops",
    "django",
    "docker",
    "elasticsearch",
    "etl",
    "fastapi",
    "feature_engineering",
    "figma",
    "flask",
    "gcp",
    "git",
    "github",
    "github_actions",
    "gitlab",
    "go",
    "gpt",
    "graphql",
    "html",
    "hubspot",
    "huggingface",
    "java",
    "javascript",
    "jenkins",
    "jira",
    "jupyter",
    "kafka",
    "keras",
    "kubernetes",
    "langchain",
    "lightgbm",
    "linux",
    "llm",
    "looker",
    "matplotlib",
    "miro",
    "mixpanel",
    "mlflow",
    "mlops",
    "mongodb",
    "mysql",
    "networking",
    "nextjs",
    "nlp",
    "nodejs",
    "notion",
    "numpy",
    "opencv",
    "oracle",
    "pandas",
    "penetration_testing",
    "platform_engineering",
    "plotly",
    "polars",
    "postgresql",
    "power_bi",
    "prefect",
    "product_analytics",
    "product_management_tools",
    "prometheus",
    "pytorch",
    "python",
    "qa_automation",
    "rag",
    "react",
    "redis",
    "rest",
    "rust",
    "salesforce",
    "scala",
    "scikit-learn",
    "scikit_learn",
    "seaborn",
    "security",
    "snowflake",
    "spark",
    "spring_boot",
    "sql",
    "sqlite",
    "statistics",
    "tableau",
    "terraform",
    "tensorflow",
    "time_series",
    "transformers",
    "typescript",
    "ux_research",
    "vertex_ai",
    "vue",
    "wandb",
    "xgboost",
    "zendesk",
}

TECH_SIGNAL_PATTERNS = [
    re.compile(pattern, re.I)
    for pattern in (
        r"(^|_)(python|java|javascript|typescript|react|angular|vue|nodejs|html|css|graphql|api|sql|postgres|mysql|mongodb|redis|elasticsearch|oracle|sqlite|snowflake|bigquery)(_|$)",
        r"(^|_)(docker|kubernetes|terraform|aws|azure|gcp|linux|git|jenkins|github_actions|airflow|spark|kafka|dbt|databricks|mlflow)(_|$)",
        r"(^|_)(machine_learning|deep_learning|computer_vision|nlp|pytorch|tensorflow|scikit|xgboost|llm|rag|langchain|bert|gpt)(_|$)",
        r"(^|_)(tableau|power_bi|looker|figma|jira|confluence|salesforce|hubspot|zendesk|amplitude|mixpanel)(_|$)",
        r"(^|_)(security|cyber|network|systems|platform|devops|qa)(_|$)",
    )
]


@dataclass(slots=True)
class CleanedRecord:
    kept: bool
    record: Optional[dict]
    cleaned_skills: list[str]
    removed_skills: list[str]
    decision: str
    technical_signal_count: int


@dataclass(slots=True)
class TechIndustryCleaner:
    esco_reference: ESCOReference = field(default_factory=ESCOReference.load)

    def clean_skills(self, raw_skills: Iterable[str]) -> tuple[list[str], list[str]]:
        cleaned: list[str] = []
        removed: list[str] = []
        seen: set[str] = set()
        for raw_skill in raw_skills:
            skill = normalize_skill(str(raw_skill), fuzzy=False)
            if not skill:
                normalized_raw = _normalize_label(str(raw_skill))
                if normalized_raw:
                    removed.append(normalized_raw)
                continue
            if skill in seen:
                continue
            seen.add(skill)
            if self._is_noise_skill(skill):
                removed.append(skill)
                continue
            cleaned.append(skill)
        return cleaned, removed

    def clean_record(self, record: dict) -> CleanedRecord:
        raw_skills = record.get("skills", [])
        if isinstance(raw_skills, str):
            raw_skills = [s.strip() for s in raw_skills.split(";") if s.strip()]

        cleaned_skills, removed_skills = self.clean_skills(raw_skills)
        if len(cleaned_skills) < 2:
            return CleanedRecord(
                kept=False,
                record=None,
                cleaned_skills=cleaned_skills,
                removed_skills=removed_skills,
                decision="insufficient_skills_after_cleanup",
                technical_signal_count=self._technical_signal_count(cleaned_skills),
            )

        technical_signal_count = self._technical_signal_count(cleaned_skills)
        explicit_reason = self._explicit_keep_reason(record, technical_signal_count)
        if explicit_reason:
            updated = dict(record)
            updated["skills"] = cleaned_skills
            return CleanedRecord(
                kept=True,
                record=updated,
                cleaned_skills=cleaned_skills,
                removed_skills=removed_skills,
                decision=explicit_reason,
                technical_signal_count=technical_signal_count,
            )

        if self._should_infer_tech_industry(record, cleaned_skills, technical_signal_count):
            updated = dict(record)
            updated["skills"] = cleaned_skills
            return CleanedRecord(
                kept=True,
                record=updated,
                cleaned_skills=cleaned_skills,
                removed_skills=removed_skills,
                decision="inferred_tech_industry",
                technical_signal_count=technical_signal_count,
            )

        return CleanedRecord(
            kept=False,
            record=None,
            cleaned_skills=cleaned_skills,
            removed_skills=removed_skills,
            decision="outside_tech_industry_scope",
            technical_signal_count=technical_signal_count,
        )

    def _is_noise_skill(self, skill: str) -> bool:
        if skill in HARD_NOISE_SKILLS:
            return True
        normalized = _normalize_label(skill)
        for pattern in HARD_NOISE_PATTERNS:
            if pattern.search(normalized):
                return True
        return False

    def _technical_signal_count(self, skills: Iterable[str]) -> int:
        return sum(1 for skill in skills if self._is_technical_signal_skill(skill))

    def _is_technical_signal_skill(self, skill: str) -> bool:
        normalized = _normalize_label(skill)
        if normalized in self.esco_reference.skill_terms:
            return True
        if normalized in TECH_SIGNAL_SKILLS:
            return True
        return any(pattern.search(normalized) for pattern in TECH_SIGNAL_PATTERNS)

    def _explicit_keep_reason(self, record: dict, technical_signal_count: int) -> Optional[str]:
        industry = _normalize_label(record.get("industry", ""))
        if industry in EXPLICIT_TECH_INDUSTRIES:
            return "explicit_tech_industry"
        if industry in CONDITIONAL_TECH_INDUSTRIES and technical_signal_count >= 2:
            return "conditional_tech_industry"
        return None

    def _should_infer_tech_industry(
        self,
        record: dict,
        cleaned_skills: list[str],
        technical_signal_count: int,
    ) -> bool:
        industry = _normalize_label(record.get("industry", ""))
        if industry not in UNKNOWN_INDUSTRY_VALUES:
            return False
        if technical_signal_count < 2:
            return False

        title_text = _title_text(record)
        title_is_tech = any(pattern.search(title_text) for pattern in TECH_TITLE_PATTERNS)
        if not title_is_tech:
            return False

        profile_group = _normalize_label(record.get("profile_group", ""))
        source = _normalize_label(record.get("source", ""))
        score = 0

        score += 2  # tech-like title is mandatory at this point
        if profile_group in TECH_PROFILE_GROUPS:
            score += 1
        if technical_signal_count >= 4:
            score += 1
        if source.startswith("stackoverflow_survey") and profile_group in {"software", "data_ai"}:
            score += 1
        if self._matches_esco_occupation(title_text):
            score += 1
        if any(pattern.search(title_text) for pattern in NEGATIVE_UNKNOWN_TITLE_PATTERNS):
            score -= 2

        return score >= 3 and len(cleaned_skills) >= 2

    def _matches_esco_occupation(self, title_text: str) -> bool:
        if not self.esco_reference.occupation_terms:
            return False
        normalized = _normalize_label(title_text)
        return normalized in self.esco_reference.occupation_terms
