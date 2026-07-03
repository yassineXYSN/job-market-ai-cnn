#!/usr/bin/env python3
"""
Job Market AI — Data Extraction Pipeline (Datasets A, B, C, D, E + Final Merge)
=================================================================================
Run from project root:
    python scripts/extract_all.py                      # all datasets + merge
    python scripts/extract_all.py --datasets A B C     # specific datasets
    python scripts/extract_all.py --merge-only         # only final merge
    python scripts/extract_all.py --resume             # skip already-done datasets

Outputs:
    data/processed/dataset_A.jsonl
    data/processed/dataset_B.jsonl
    data/processed/dataset_C.jsonl
    data/processed/dataset_D.jsonl
    data/processed/dataset_E.jsonl
    data/final/unified_dataset.jsonl
    data/final/unified_dataset.csv
"""

import argparse
import csv
import hashlib
import json
import logging
import os
import re
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from tqdm import tqdm

# ─────────────────────────────────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────────────────────────────────
ROOT        = Path(__file__).resolve().parent.parent
DATA_RAW    = ROOT / "data"
DATA_PROC   = ROOT / "data" / "processed"
DATA_FINAL  = ROOT / "data" / "final"
CHECKPOINTS = ROOT / "checkpoints"

for d in (DATA_PROC, DATA_FINAL, CHECKPOINTS):
    d.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(ROOT / "extraction.log", encoding="utf-8"),
    ],
)
log = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# CHECKPOINT HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def load_checkpoint(name: str) -> dict:
    p = CHECKPOINTS / f"{name}.json"
    if p.exists():
        with open(p) as f:
            return json.load(f)
    return {}

def save_checkpoint(name: str, data: dict):
    p = CHECKPOINTS / f"{name}.json"
    with open(p, "w") as f:
        json.dump(data, f)

def mark_done(name: str):
    save_checkpoint(name, {"done": True, "finished_at": datetime.now(timezone.utc).isoformat()})

def is_done(name: str) -> bool:
    return load_checkpoint(name).get("done", False)

# ─────────────────────────────────────────────────────────────────────────────
# ░░░░░░░░░░░░░░░░░  NORMALIZATION LAYER  ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░
# ─────────────────────────────────────────────────────────────────────────────

SKILL_ALIASES: dict[str, str] = {
    "scikit learn": "scikit_learn", "sklearn": "scikit_learn",
    "scikit-learn": "scikit_learn",
    "node.js": "nodejs", "node js": "nodejs",
    "react.js": "react", "reactjs": "react",
    "vue.js": "vue", "vuejs": "vue",
    "angular.js": "angular", "angularjs": "angular",
    "google cloud": "gcp", "google cloud platform": "gcp",
    "amazon web services": "aws", "amazon aws": "aws",
    "microsoft azure": "azure",
    "power bi": "power_bi", "powerbi": "power_bi",
    "ci/cd": "ci_cd", "cicd": "ci_cd", "ci-cd": "ci_cd",
    "machine learning": "machine_learning",
    "deep learning": "deep_learning",
    "natural language processing": "nlp",
    "computer vision": "computer_vision",
    "hugging face": "huggingface", "huggingface transformers": "huggingface",
    "github actions": "github_actions",
    "google analytics": "google_analytics",
    "c++": "cpp", "c#": "csharp", "c sharp": "csharp",
    "objective-c": "objective_c",
    "ms sql": "mssql", "microsoft sql server": "mssql",
    "postgresql": "postgresql", "postgres": "postgresql",
    "mongodb": "mongodb", "mongo": "mongodb",
    "elasticsearch": "elasticsearch", "elastic search": "elasticsearch",
    "apache spark": "spark", "pyspark": "spark",
    "apache kafka": "kafka",
    "apache hadoop": "hadoop",
    "apache airflow": "airflow",
    "terraform": "terraform", "hashicorp terraform": "terraform",
    "kubernetes": "kubernetes", "k8s": "kubernetes",
    "docker compose": "docker", "dockerfile": "docker",
    "github": "git", "gitlab": "git", "bitbucket": "git",
    "jupyter notebook": "jupyter", "jupyter lab": "jupyter",
    "ms excel": "excel", "microsoft excel": "excel",
    "ms office": "microsoft_office", "microsoft office": "microsoft_office",
    "tableau desktop": "tableau",
    "looker studio": "looker",
    "google bigquery": "bigquery",
    "amazon redshift": "redshift",
    "amazon s3": "aws",
    "flask api": "flask",
    "fastapi": "fastapi", "fast api": "fastapi",
    "spring boot": "spring_boot",
    "rest api": "rest", "restful": "rest", "rest apis": "rest",
    "graphql": "graphql", "graph ql": "graphql",
    "html/css": "html", "html5": "html", "css3": "css",
    "agile methodology": "agile", "agile/scrum": "agile",
    "scrum methodology": "scrum",
    "project management": "project_management",
    "communication skills": "communication",
    "problem solving": "problem_solving",
    "data analysis": "data_analysis",
    "data visualization": "data_visualization",
    "statistical analysis": "statistics",
    "linear regression": "statistics",
    "time series": "time_series", "time-series": "time_series",
    "transfer learning": "deep_learning",
    "reinforcement learning": "reinforcement_learning",
    "feature engineering": "feature_engineering",
}

SKILL_KEYWORDS: set[str] = {
    # Languages
    "python", "java", "javascript", "typescript", "r", "scala", "cpp",
    "csharp", "golang", "rust", "swift", "kotlin", "ruby", "php",
    "matlab", "bash", "shell", "perl", "lua",
    # Data & ML
    "sql", "nosql", "spark", "hadoop", "kafka", "airflow", "dbt",
    "pandas", "numpy", "scikit_learn", "tensorflow", "pytorch", "keras",
    "xgboost", "lightgbm", "huggingface", "nlp", "computer_vision",
    "deep_learning", "machine_learning", "reinforcement_learning",
    "time_series", "feature_engineering", "statistics",
    # Cloud & Infra
    "aws", "azure", "gcp", "docker", "kubernetes", "terraform",
    "ansible", "jenkins", "github_actions", "ci_cd", "linux", "unix",
    "vagrant", "helm", "prometheus", "grafana", "datadog",
    # Databases
    "postgresql", "mysql", "mongodb", "redis", "elasticsearch",
    "snowflake", "bigquery", "redshift", "cassandra", "mssql",
    "sqlite", "oracle", "dynamodb", "neo4j", "hbase",
    # Visualization & BI
    "tableau", "power_bi", "looker", "matplotlib", "plotly",
    "seaborn", "d3", "excel", "google_analytics",
    # Web & Dev
    "react", "angular", "vue", "nodejs", "django", "flask", "fastapi",
    "spring_boot", "rest", "graphql", "html", "css", "wordpress",
    # MLOps & Tooling
    "mlflow", "kubeflow", "sagemaker", "vertex_ai", "wandb",
    "git", "jupyter", "vscode", "linux",
    # Business & Soft
    "agile", "scrum", "jira", "confluence", "project_management",
    "communication", "leadership", "microsoft_office",
    # Security
    "cybersecurity", "penetration_testing", "siem", "firewall",
    # Finance & Business
    "accounting", "financial_modeling", "bloomberg",
    "risk_management", "sap", "salesforce",
    # Data Analysis
    "data_analysis", "data_visualization", "a_b_testing",
}

# Profiles that map to broad groups
PROFILE_TO_GROUP: dict[str, str] = {
    "data_scientist": "data_ai", "ml_engineer": "data_ai",
    "data_engineer": "data_ai", "data_analyst": "data_ai",
    "mlops_engineer": "data_ai", "ai_researcher": "data_ai",
    "nlp_engineer": "data_ai", "cv_engineer": "data_ai",
    "backend_developer": "software", "frontend_developer": "software",
    "fullstack_developer": "software", "mobile_developer": "software",
    "devops_engineer": "software", "cloud_architect": "software",
    "security_engineer": "software", "qa_engineer": "software",
    "blockchain_developer": "software", "embedded_engineer": "software",
    "product_manager": "product", "scrum_master": "product",
    "ux_designer": "design", "ui_designer": "design",
    "digital_marketer": "marketing", "marketing_manager": "marketing",
    "seo_specialist": "marketing", "content_writer": "marketing",
    "pr_specialist": "marketing",
    "financial_analyst": "finance", "accountant": "finance",
    "risk_analyst": "finance", "investment_analyst": "finance",
    "business_analyst": "business", "sales_manager": "business",
    "operations_manager": "operations",
    "hr_manager": "hr", "recruiter": "hr",
    "project_manager": "management", "tech_lead": "management",
    "engineering_manager": "management",
    "mechanical_engineer": "engineering", "electrical_engineer": "engineering",
    "civil_engineer": "engineering",
    "legal": "other", "chef": "other",
    "healthcare_specialist": "other", "teacher": "other",
}

# Raw job title → normalized slug
JOB_TITLE_MAP: dict[str, str] = {
    # Data & AI
    "data scientist": "data_scientist",
    "senior data scientist": "data_scientist",
    "lead data scientist": "data_scientist",
    "principal data scientist": "data_scientist",
    "machine learning engineer": "ml_engineer",
    "ml engineer": "ml_engineer",
    "senior ml engineer": "ml_engineer",
    "ai engineer": "ml_engineer",
    "artificial intelligence engineer": "ml_engineer",
    "data engineer": "data_engineer",
    "senior data engineer": "data_engineer",
    "big data engineer": "data_engineer",
    "etl developer": "data_engineer",
    "etl engineer": "data_engineer",
    "data analyst": "data_analyst",
    "senior data analyst": "data_analyst",
    "business intelligence analyst": "data_analyst",
    "bi analyst": "data_analyst",
    "data analytics": "data_analyst",
    "mlops engineer": "mlops_engineer",
    "ml ops engineer": "mlops_engineer",
    "machine learning operations": "mlops_engineer",
    "ai researcher": "ai_researcher",
    "research scientist": "ai_researcher",
    "applied scientist": "ai_researcher",
    "nlp engineer": "nlp_engineer",
    "natural language processing engineer": "nlp_engineer",
    "computer vision engineer": "cv_engineer",
    # Software
    "software engineer": "backend_developer",
    "software developer": "backend_developer",
    "backend developer": "backend_developer",
    "back end developer": "backend_developer",
    "backend engineer": "backend_developer",
    "java developer": "backend_developer",
    "python developer": "backend_developer",
    "dotnet developer": "backend_developer",
    ".net developer": "backend_developer",
    "c# developer": "backend_developer",
    "frontend developer": "frontend_developer",
    "front end developer": "frontend_developer",
    "frontend engineer": "frontend_developer",
    "web developer": "frontend_developer",
    "web designer": "ui_designer",
    "full stack developer": "fullstack_developer",
    "fullstack developer": "fullstack_developer",
    "full-stack developer": "fullstack_developer",
    "mobile developer": "mobile_developer",
    "ios developer": "mobile_developer",
    "android developer": "mobile_developer",
    "react native developer": "mobile_developer",
    "devops engineer": "devops_engineer",
    "site reliability engineer": "devops_engineer",
    "sre": "devops_engineer",
    "cloud engineer": "cloud_architect",
    "cloud architect": "cloud_architect",
    "cloud solutions architect": "cloud_architect",
    "aws architect": "cloud_architect",
    "security engineer": "security_engineer",
    "cybersecurity analyst": "security_engineer",
    "information security analyst": "security_engineer",
    "network security engineer": "security_engineer",
    "penetration tester": "security_engineer",
    "qa engineer": "qa_engineer",
    "quality assurance engineer": "qa_engineer",
    "test engineer": "qa_engineer",
    "automation testing": "qa_engineer",
    "blockchain developer": "blockchain_developer",
    "embedded engineer": "embedded_engineer",
    # Product & Design
    "product manager": "product_manager",
    "senior product manager": "product_manager",
    "product owner": "product_manager",
    "scrum master": "scrum_master",
    "ux designer": "ux_designer",
    "ui designer": "ui_designer",
    "ui/ux designer": "ux_designer",
    "graphic designer": "ui_designer",
    "web designing": "ui_designer",
    # Marketing
    "digital marketing": "digital_marketer",
    "digital media": "digital_marketer",
    "marketing coordinator": "marketing_manager",
    "marketing manager": "marketing_manager",
    "seo specialist": "seo_specialist",
    "content writer": "content_writer",
    "public relations": "pr_specialist",
    "pmo": "project_manager",
    # Finance
    "financial analyst": "financial_analyst",
    "accountant": "accountant",
    "accounting": "accountant",
    "risk analyst": "risk_analyst",
    # Business
    "business analyst": "business_analyst",
    "sales manager": "sales_manager",
    "operations manager": "operations_manager",
    # Salesforce (must come before any "sales" catch-all — explicit beats substring)
    "salesforce developer": "backend_developer",
    "salesforce engineer": "backend_developer",
    "salesforce architect": "backend_developer",
    "salesforce consultant": "backend_developer",
    "salesforce administrator": "backend_developer",
    "salesforce admin": "backend_developer",
    "salesforce solution architect": "backend_developer",
    "salesforce lead developer": "backend_developer",
    "pre sales solution architect": "backend_developer",
    "presales solution architect": "backend_developer",
    # Developer Advocate / DevRel (must be explicit — "advocate" alone was wrongly → legal)
    "developer advocate": "backend_developer",
    "senior developer advocate": "backend_developer",
    "developer evangelist": "backend_developer",
    "developer relations": "backend_developer",
    "devrel engineer": "backend_developer",
    "developer experience": "backend_developer",
    "developer productivity": "backend_developer",
    # HR
    "hr manager": "hr_manager",
    "human resources": "hr_manager",
    "recruiter": "recruiter",
    # Management
    "project manager": "project_manager",
    "program manager": "project_manager",
    "tech lead": "tech_lead",
    "engineering manager": "engineering_manager",
    # Engineering
    "mechanical engineer": "mechanical_engineer",
    "electrical engineer": "electrical_engineer",
    "civil engineer": "civil_engineer",
    "mechanical": "mechanical_engineer",
    # Other
    "chef": "chef",
    "health and fitness": "healthcare_specialist",
    "healthcare": "healthcare_specialist",
    "teacher": "teacher",
    "arts": "creative_director",
    "hadoop": "data_engineer",
    "database": "data_engineer",
    "sap developer": "backend_developer",
    "testing": "qa_engineer",
}

EDUCATION_MAP: dict[str, str] = {
    "bachelor": "bachelor", "b.sc": "bachelor", "b.tech": "bachelor",
    "b.s.": "bachelor", "b.eng": "bachelor", "ba": "bachelor",
    "bs": "bachelor", "undergraduate": "bachelor",
    "master": "master", "m.sc": "master", "m.s.": "master",
    "mba": "master", "m.eng": "master", "m.tech": "master",
    "postgraduate": "master",
    "phd": "phd", "ph.d": "phd", "doctorate": "phd", "doctoral": "phd",
    "high school": "high_school", "secondary": "high_school",
    "diploma": "high_school", "a-level": "high_school",
    "associate": "bachelor",
    "bootcamp": "bootcamp", "boot camp": "bootcamp",
    "some college": "high_school", "no degree": "none",
    "primary": "none", "elementary": "none",
}

COUNTRY_TO_REGION: dict[str, str] = {
    "united states of america": "north_america",
    "united states": "north_america", "us": "north_america",
    "usa": "north_america", "canada": "north_america",
    "mexico": "latam", "brazil": "latam", "argentina": "latam",
    "colombia": "latam", "chile": "latam", "peru": "latam",
    "united kingdom": "europe", "germany": "europe", "france": "europe",
    "netherlands": "europe", "spain": "europe", "italy": "europe",
    "sweden": "europe", "norway": "europe", "denmark": "europe",
    "finland": "europe", "switzerland": "europe", "poland": "europe",
    "portugal": "europe", "austria": "europe", "belgium": "europe",
    "ireland": "europe", "czech republic": "europe", "ukraine": "europe",
    "russia": "europe", "turkey": "europe",
    "india": "asia", "china": "asia", "japan": "asia",
    "south korea": "asia", "singapore": "asia", "indonesia": "asia",
    "pakistan": "asia", "bangladesh": "asia", "vietnam": "asia",
    "philippines": "asia", "thailand": "asia", "malaysia": "asia",
    "israel": "asia", "uae": "asia", "saudi arabia": "asia",
    "nigeria": "africa", "south africa": "africa", "kenya": "africa",
    "egypt": "africa", "ghana": "africa", "ethiopia": "africa",
    "australia": "oceania", "new zealand": "oceania",
}

SENIORITY_MAP: dict[str, str] = {
    "entry level": "junior", "entry-level": "junior",
    "internship": "junior", "associate": "junior",
    "mid-senior level": "mid", "mid senior level": "mid",
    "mid level": "mid", "mid-level": "mid",
    "senior": "senior", "senior level": "senior",
    "director": "lead", "executive": "lead", "vice president": "lead",
    "c-suite": "lead", "cto": "lead", "ceo": "lead",
}

DEVTYPE_MAP: dict[str, str] = {
    "developer, full-stack": "fullstack_developer",
    "developer, back-end": "backend_developer",
    "developer, front-end": "frontend_developer",
    "developer, mobile": "mobile_developer",
    "developer, desktop or enterprise applications": "backend_developer",
    "data scientist or machine learning specialist": "data_scientist",
    "data or business analyst": "data_analyst",
    "database administrator": "data_engineer",
    "engineer, data": "data_engineer",
    "devops specialist": "devops_engineer",
    "site reliability engineer": "devops_engineer",
    "cloud infrastructure engineer": "cloud_architect",
    "security professional": "security_engineer",
    "developer, embedded applications or devices": "embedded_engineer",
    "developer, game or graphics": "backend_developer",
    "developer, qa or test": "qa_engineer",
    "research & development role": "ai_researcher",
    "scientist": "ai_researcher",
    "product manager": "product_manager",
    "designer": "ux_designer",
    "system administrator": "devops_engineer",
    "academic researcher": "ai_researcher",
    "educator": "teacher",
    "marketing or sales professional": "marketing_manager",
    "project manager": "project_manager",
    "engineering manager": "engineering_manager",
    "senior executive (c-suite, vp, etc.)": "engineering_manager",
    # SO DevType values that were falling through to slugify
    "developer, experience": "backend_developer",
    "developer experience": "backend_developer",
    "developer advocate": "backend_developer",
    "developer, advocate": "backend_developer",
    "developer, devops": "devops_engineer",
    "developer, site reliability": "devops_engineer",
    "developer, security": "security_engineer",
}

# ── Precompiled fast-extraction patterns (built once at import time) ──────────
# Single combined regex: one pass finds ALL skills instead of 60+ individual searches.
# Sort longest-first so e.g. "scikit_learn" matches before "sci".
_SKILL_PATTERN = re.compile(
    r"\b(?:" + "|".join(re.escape(s) for s in sorted(SKILL_KEYWORDS, key=len, reverse=True)) + r")\b"
)
# Aliases: replace alias strings in text before matching
_ALIAS_PATTERN = re.compile(
    "|".join(re.escape(k) for k in sorted(SKILL_ALIASES.keys(), key=len, reverse=True))
)

def _apply_aliases(text: str) -> str:
    return _ALIAS_PATTERN.sub(lambda m: SKILL_ALIASES[m.group()], text)

SO_SKILL_COLUMNS = [
    "LanguageHaveWorkedWith",
    "DatabaseHaveWorkedWith",
    "PlatformHaveWorkedWith",
    "WebframeHaveWorkedWith",
    "ToolsTechHaveWorkedWith",
    "MiscTechHaveWorkedWith",
    "EmbeddedTechHaveWorkedWith",
]

SO_EDLEVEL_MAP: dict[str, str] = {
    "bachelor's degree": "bachelor",
    "master's degree": "master",
    "some college/university study without earning a degree": "high_school",
    "secondary school": "high_school",
    "associate degree": "bachelor",
    "professional degree (jd, md, ph.d, ed.d, etc.)": "phd",
    "primary/elementary school": "none",
    "some college, no degree": "high_school",
}

# ─────────────────────────────────────────────────────────────────────────────
# ░░░░░░░░░░░░░░░░░  SHARED HELPERS  ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░
# ─────────────────────────────────────────────────────────────────────────────

def normalize_skill(s: str) -> str:
    """Lowercase, de-alias, strip special chars → underscore slug."""
    if not isinstance(s, str):
        return ""
    s = s.strip().lower()
    s = SKILL_ALIASES.get(s, s)
    # Remove trailing/leading noise
    s = re.sub(r"\s+", "_", s)
    s = re.sub(r"[^a-z0-9_]", "", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s


def normalize_profile(raw: str) -> str:
    """Map a raw job title/category string to a normalized profile slug."""
    if not isinstance(raw, str):
        return "unknown"
    key = raw.strip().lower()
    # Normalize commas used as separators (e.g. SO survey "Developer, Experience" → "developer experience")
    key = re.sub(r"\s*,\s*", " ", key)
    # Direct match
    if key in JOB_TITLE_MAP:
        return JOB_TITLE_MAP[key]
    # Partial match — sort longest key first so specific phrases beat short substrings
    # e.g. "developer advocate" matches before "advocate", "salesforce developer" before "sales"
    for k in sorted(JOB_TITLE_MAP.keys(), key=len, reverse=True):
        if k in key:
            return JOB_TITLE_MAP[k]
    # Fallback: slugify
    slug = re.sub(r"[^a-z0-9]+", "_", key).strip("_")
    return slug or "unknown"


def get_profile_group(profile: str) -> str:
    return PROFILE_TO_GROUP.get(profile, "other")


def normalize_edu(raw: str) -> str:
    if not isinstance(raw, str):
        return "unknown"
    key = raw.strip().lower()
    for k, v in EDUCATION_MAP.items():
        if k in key:
            return v
    return "unknown"


def years_to_seniority(years) -> str:
    try:
        y = int(float(years))
    except (TypeError, ValueError):
        return "unknown"
    if y < 0:
        return "unknown"
    if y <= 1:
        return "junior"
    if y <= 4:
        return "mid"
    if y <= 9:
        return "senior"
    return "lead"


def normalize_salary(amount, pay_period):
    MULTIPLIERS = {
        "hourly": 2080, "hour": 2080,
        "weekly": 52, "week": 52,
        "biweekly": 26,
        "monthly": 12, "month": 12,
        "yearly": 1, "year": 1, "annual": 1, "annually": 1,
    }
    try:
        amount = float(amount)
    except (TypeError, ValueError):
        return None
    try:
        if pd.isna(amount):
            return None
    except (TypeError, ValueError):
        return None
    # Safely convert pay_period to lowercase string regardless of its type
    try:
        period = str(pay_period).strip().lower()
    except Exception:
        period = "yearly"
    if not period or period in ("nan", "none", ""):
        period = "yearly"
    mult = MULTIPLIERS.get(period, 1)
    annual = round(amount * mult)
    if annual < 5_000 or annual > 5_000_000:
        return None
    return annual


def country_to_region(country: str) -> str:
    if not isinstance(country, str):
        return "unknown"
    return COUNTRY_TO_REGION.get(country.strip().lower(), "unknown")


def extract_skills_from_text(text: str) -> list[str]:
    """Single-pass keyword extraction using precompiled combined regex.
    ~30-50x faster than the old per-skill loop."""
    if not isinstance(text, str) or not text:
        return []
    t = _apply_aliases(text.lower())
    return sorted(set(_SKILL_PATTERN.findall(t)))


def make_record(
    source: str,
    record_type: str,
    profile_raw: str,
    profile: str,
    skills: list[str],
    seniority: str = "unknown",
    education_level: str = "unknown",
    years_experience: int = -1,
    salary_usd_annual=None,
    location_region: str = "unknown",
    industry: str = "unknown",
    year: int = 2024,
    idx: int = 0,
) -> dict:
    prefix = {"cv": "CV", "job_posting": "JP", "survey": "SV"}[record_type]
    src_abbr = source[:3].upper()
    return {
        "id": f"{src_abbr}_{prefix}_{idx:07d}",
        "source": source,
        "record_type": record_type,
        "profile_raw": profile_raw,
        "profile": profile,
        "profile_group": get_profile_group(profile),
        "skills": skills,
        "seniority": seniority,
        "education_level": education_level,
        "years_experience": years_experience,
        "salary_usd_annual": salary_usd_annual,
        "location_region": location_region,
        "industry": industry,
        "year": year,
        "has_salary": salary_usd_annual is not None,
        "has_seniority": seniority != "unknown",
        "has_education": education_level != "unknown",
    }


# ─────────────────────────────────────────────────────────────────────────────
# ░░░░░░░░░░░░░░░░░  DATASET A — EXISTING CLEAN DATA  ░░░░░░░░░░░░░░░░░░░░░░░
# ─────────────────────────────────────────────────────────────────────────────

def extract_A():
    out_path = DATA_PROC / "dataset_A.jsonl"
    ck = "dataset_A"
    if is_done(ck):
        log.info("[A] Already done — skipping.")
        return

    log.info("[A] Extracting existing clean data (real_cvs.jsonl + real_merged.csv)...")
    records = []
    idx = 0

    # real_cvs.jsonl
    jsonl_path = DATA_RAW / "real_cvs.jsonl"
    if jsonl_path.exists():
        with open(jsonl_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                skills = [normalize_skill(s) for s in r.get("skills_raw", [])]
                skills = [s for s in skills if s and len(s) > 1]
                if not skills:
                    continue
                profile_raw = r.get("profile", "unknown")
                profile = normalize_profile(profile_raw)
                records.append(make_record(
                    source="existing_real_cvs",
                    record_type="cv",
                    profile_raw=profile_raw,
                    profile=profile,
                    skills=skills,
                    year=2023,
                    idx=idx,
                ))
                idx += 1
        log.info(f"[A] real_cvs.jsonl → {idx} records")
    else:
        log.warning(f"[A] real_cvs.jsonl not found at {jsonl_path}")

    # real_merged.csv (may overlap — dedup handled in final merge)
    csv_path = DATA_RAW / "real_merged.csv"
    if csv_path.exists():
        before = idx
        df = pd.read_csv(csv_path, dtype=str)
        for _, row in df.iterrows():
            skills_raw = str(row.get("skills", ""))
            skills = [normalize_skill(s) for s in re.split(r"[,;]+", skills_raw)]
            skills = [s for s in skills if s and len(s) > 1]
            if not skills:
                continue
            profile_raw = str(row.get("profile", "unknown")).strip()
            profile = normalize_profile(profile_raw)
            records.append(make_record(
                source="existing_real_merged",
                record_type="cv",
                profile_raw=profile_raw,
                profile=profile,
                skills=skills,
                year=2023,
                idx=idx,
            ))
            idx += 1
        log.info(f"[A] real_merged.csv → {idx - before} records")
    else:
        log.warning(f"[A] real_merged.csv not found at {csv_path}")

    with open(out_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    if len(records) == 0:
        log.warning(
            "[A] No records written — real_cvs.jsonl and real_merged.csv were not found. "
            "Dataset A checkpoint NOT marked done so it will retry on next run."
        )
        # Do not mark done — allow a future run to pick them up if files are added
        return

    log.info(f"[A] ✅ Wrote {len(records)} records → {out_path}")
    mark_done(ck)


# ─────────────────────────────────────────────────────────────────────────────
# ░░░░░░░░░░░░░░░░░  DATASET B — AI RESUME SCREENING  ░░░░░░░░░░░░░░░░░░░░░░░
# ─────────────────────────────────────────────────────────────────────────────

def extract_B():
    out_path = DATA_PROC / "dataset_B.jsonl"
    ck = "dataset_B"
    if is_done(ck):
        log.info("[B] Already done — skipping.")
        return

    src_path = DATA_RAW / "AI_Resume_Screening.csv"
    if not src_path.exists():
        log.warning(f"[B] File not found: {src_path}")
        return

    log.info("[B] Extracting AI_Resume_Screening.csv...")
    df = pd.read_csv(src_path, dtype=str)
    records = []
    idx = 0
    skipped = 0

    for _, row in df.iterrows():
        # Skills: split on / or , or ;
        raw_skills = str(row.get("Skills", ""))
        skills = [normalize_skill(s) for s in re.split(r"[/,;]+", raw_skills)]
        skills = [s for s in skills if s and len(s) > 1]
        if not skills:
            skipped += 1
            continue

        profile_raw = str(row.get("Job Role", "unknown")).strip()
        profile = normalize_profile(profile_raw)

        exp_raw = row.get("Experience (Years)", "")
        try:
            years_exp = int(float(str(exp_raw)))
        except (ValueError, TypeError):
            years_exp = -1

        seniority = years_to_seniority(years_exp) if years_exp >= 0 else "unknown"
        edu = normalize_edu(str(row.get("Education", "")))

        salary_raw = row.get("Salary Expectation ($)", None)
        salary = normalize_salary(salary_raw, "yearly")

        # Certifications → add as extra skills if recognizable
        certs_raw = str(row.get("Certifications", ""))
        if certs_raw and certs_raw.lower() not in ("none", "nan", ""):
            cert_skills = [normalize_skill(c) for c in re.split(r"[,;]+", certs_raw)]
            skills += [s for s in cert_skills if s and len(s) > 1]
        skills = sorted(set(skills))

        records.append(make_record(
            source="ai_resume_screening",
            record_type="cv",
            profile_raw=profile_raw,
            profile=profile,
            skills=skills,
            seniority=seniority,
            education_level=edu,
            years_experience=years_exp,
            salary_usd_annual=salary,
            location_region="unknown",
            industry="technology",
            year=2024,
            idx=idx,
        ))
        idx += 1

    with open(out_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    log.info(f"[B] ✅ Wrote {len(records)} records (skipped {skipped}) → {out_path}")
    mark_done(ck)


# ─────────────────────────────────────────────────────────────────────────────
# ░░░░░░░░░░░░░░░░░  DATASET C — JOB POSTINGS (RELATIONAL)  ░░░░░░░░░░░░░░░░░
# ─────────────────────────────────────────────────────────────────────────────

def _build_salary_dict(salaries_df: pd.DataFrame) -> dict:
    """job_id → annual USD salary"""
    d = {}
    for _, row in salaries_df.iterrows():
        jid = str(row.get("job_id", ""))
        salary = None
        for col in ("med_salary", "max_salary", "min_salary"):
            val = row.get(col)
            if pd.notna(val):
                try:
                    salary = normalize_salary(float(val), str(row.get("pay_period", "YEARLY")))
                    if salary:
                        break
                except (TypeError, ValueError):
                    pass
        if salary and str(row.get("currency", "USD")).upper() == "USD":
            d[jid] = salary
    return d


def _build_industry_dict(job_ind_df: pd.DataFrame, ind_map_df: pd.DataFrame) -> dict:
    """job_id → industry_name"""
    if ind_map_df.empty or "industry_id" not in ind_map_df.columns:
        return {}
    ind_lookup = {}
    for _, row in ind_map_df.iterrows():
        key = str(row.get("industry_id", "")).strip()
        val = str(row.get("industry_name", "unknown")).strip()
        if val.lower() in ("nan", "none", ""):
            val = "unknown"
        ind_lookup[key] = val
    d = {}
    for _, row in job_ind_df.iterrows():
        jid = str(row.get("job_id", "")).strip()
        ind_id = str(row.get("industry_id", "")).strip()
        name = ind_lookup.get(ind_id, "unknown")
        # Extra safety: ensure name is a plain string before calling .lower()
        if not isinstance(name, str):
            name = "unknown"
        d[jid] = name.lower().replace(" ", "_")
    return d


def extract_C():
    out_path = DATA_PROC / "dataset_C.jsonl"
    ck = "dataset_C"
    ck_data = load_checkpoint(ck)

    postings_path = DATA_RAW / "job_postings" / "postings.csv"
    if not postings_path.exists():
        log.warning(f"[C] postings.csv not found at {postings_path}")
        return

    if ck_data.get("done"):
        log.info("[C] Already done — skipping.")
        return

    log.info("[C] Loading lookup tables...")

    # Load small tables into memory
    def safe_read(path):
        return pd.read_csv(path, dtype=str) if path.exists() else pd.DataFrame()

    sal_df    = safe_read(DATA_RAW / "job_postings" / "jobs" / "salaries.csv")
    ji_df     = safe_read(DATA_RAW / "job_postings" / "jobs" / "job_industries.csv")
    ind_df    = safe_read(DATA_RAW / "job_postings" / "mappings" / "industries.csv")

    salary_dict   = _build_salary_dict(sal_df)
    industry_dict = _build_industry_dict(ji_df, ind_df)
    log.info(f"[C] Lookups ready: {len(salary_dict)} salaries, {len(industry_dict)} industries")

    CHUNK_SIZE    = 50_000
    start_chunk   = int(ck_data.get("last_chunk", 0))
    total_written = int(ck_data.get("records_written", 0))

    # Count total rows for progress bar
    log.info("[C] Counting total rows (may take a moment)...")
    total_rows = sum(1 for _ in open(postings_path, encoding="utf-8", errors="replace")) - 1

    write_mode = "a" if start_chunk > 0 else "w"
    out_file = open(out_path, write_mode, encoding="utf-8")

    chunk_num = -1  # initialise so it's always defined inside except block

    try:
        chunk_iter = pd.read_csv(
            postings_path,
            chunksize=CHUNK_SIZE,
            dtype=str,
            low_memory=False,
            on_bad_lines="skip",
        )

        with tqdm(total=total_rows, desc="[C] Job Postings",
                  initial=start_chunk * CHUNK_SIZE, unit="rows") as pbar:

            for chunk_num, chunk in enumerate(chunk_iter):
                if chunk_num < start_chunk:
                    pbar.update(len(chunk))
                    continue

                # ── Vectorized chunk processing (avoids slow iterrows) ────────

                # 1. Skills: apply to whole column at once
                sd = chunk["skills_desc"].fillna("").astype(str)
                skills_list = sd.apply(extract_skills_from_text).tolist()

                # For rows still thin on skills, also scan description (truncated)
                desc_col = chunk["description"].fillna("").astype(str).str[:2000]
                for i, sk in enumerate(skills_list):
                    if len(sk) < 2:
                        extra = extract_skills_from_text(desc_col.iloc[i])
                        skills_list[i] = sorted(set(sk + extra))

                # 2. Other scalar columns — use itertuples (5-10x faster than iterrows)
                job_ids   = chunk["job_id"].fillna("").astype(str).tolist()
                titles    = chunk["title"].fillna("unknown").astype(str).tolist()
                exp_lvls  = chunk["formatted_experience_level"].fillna("").astype(str).str.strip().str.lower().tolist()
                locations = chunk["location"].fillna("").astype(str).tolist()
                list_times = chunk["listed_time"].fillna("").astype(str).tolist()

                US_STATES = frozenset(("AL","AK","AZ","AR","CA","CO","CT","DE","FL","GA",
                    "HI","ID","IL","IN","IA","KS","KY","LA","ME","MD","MA","MI","MN","MS",
                    "MO","MT","NE","NV","NH","NJ","NM","NY","NC","ND","OH","OK","OR","PA",
                    "RI","SC","SD","TN","TX","UT","VT","VA","WA","WV","WI","WY","DC"))

                for i in range(len(chunk)):
                    skills = skills_list[i]
                    if len(skills) < 2:
                        continue

                    jid       = job_ids[i]
                    title_raw = titles[i].strip()
                    profile   = normalize_profile(title_raw)
                    seniority = SENIORITY_MAP.get(exp_lvls[i], "unknown")

                    # Location → region
                    loc = locations[i]
                    region = "unknown"
                    for part in reversed([p.strip() for p in loc.split(",")]):
                        region = country_to_region(part)
                        if region != "unknown":
                            break
                    if region == "unknown" and US_STATES.intersection(loc.upper().split()):
                        region = "north_america"

                    # Year
                    year = 2024
                    lt = list_times[i]
                    if lt and lt not in ("nan", ""):
                        try:
                            year = datetime.fromtimestamp(
                                int(float(lt)) / 1000, tz=timezone.utc
                            ).year
                        except (ValueError, OSError, OverflowError):
                            pass

                    rec = make_record(
                        source="linkedin_job_postings",
                        record_type="job_posting",
                        profile_raw=title_raw,
                        profile=profile,
                        skills=skills,
                        seniority=seniority,
                        education_level="unknown",
                        years_experience=-1,
                        salary_usd_annual=salary_dict.get(jid),
                        location_region=region,
                        industry=industry_dict.get(jid, "unknown"),
                        year=year,
                        idx=total_written,
                    )
                    out_file.write(json.dumps(rec) + "\n")
                    total_written += 1

                pbar.update(len(chunk))
                # Save checkpoint every chunk
                save_checkpoint(ck, {
                    "last_chunk": chunk_num + 1,
                    "records_written": total_written,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                })
    except Exception as e:
        log.error(f"[C] Error at chunk {chunk_num}: {e}\n{traceback.format_exc()}")
        save_checkpoint(ck, {
            "last_chunk": max(chunk_num, 0),
            "records_written": total_written,
            "error": str(e),
        })
        raise
    finally:
        out_file.close()

    log.info(f"[C] ✅ Wrote {total_written} records → {out_path}")
    mark_done(ck)


# ─────────────────────────────────────────────────────────────────────────────
# ░░░░░░░░░░░░░░░░░  DATASET D — ROOT job_skills.csv  ░░░░░░░░░░░░░░░░░░░░░░░
# ─────────────────────────────────────────────────────────────────────────────

def _title_from_linkedin_url(url: str):
    """Extract job title slug from LinkedIn job URL."""
    # Pattern: /jobs/view/TITLE-at-COMPANY-JOBID
    m = re.search(r"/jobs/view/(.+?)(?:-at-|-\d{10,})", url)
    if m:
        return m.group(1).replace("-", " ").strip()
    # Fallback: everything between /view/ and last -number
    m2 = re.search(r"/view/(.+)-\d+", url)
    if m2:
        slug = m2.group(1)
        # Remove trailing -at-company part if present
        slug = re.sub(r"-at-.+$", "", slug)
        return slug.replace("-", " ").strip()
    return None


def extract_D():
    out_path = DATA_PROC / "dataset_D.jsonl"
    ck = "dataset_D"
    ck_data = load_checkpoint(ck)

    if ck_data.get("done"):
        log.info("[D] Already done — skipping.")
        return

    src_path = DATA_RAW / "job_skills.csv"
    if not src_path.exists():
        log.warning(f"[D] job_skills.csv not found at {src_path}")
        return

    log.info("[D] Extracting root job_skills.csv (1.3M rows)...")
    start_row   = ck_data.get("last_row", 0)
    total_written = ck_data.get("records_written", 0)
    CHUNK_SIZE  = 100_000
    SAVE_EVERY  = 200_000  # rows

    total_rows = sum(1 for _ in open(src_path, encoding="utf-8")) - 1
    write_mode = "a" if start_row > 0 else "w"
    out_file = open(out_path, write_mode, encoding="utf-8")
    rows_processed = 0

    try:
        with tqdm(total=total_rows, desc="[D] job_skills",
                  initial=start_row, unit="rows") as pbar:

            for chunk in pd.read_csv(src_path, chunksize=CHUNK_SIZE,
                                     dtype=str, on_bad_lines="skip"):

                # Vectorized: extract URLs and skill strings as plain lists
                urls           = chunk["job_link"].fillna("").astype(str).tolist()
                raw_skills_col = chunk["job_skills"].fillna("").astype(str).tolist()

                for i in range(len(chunk)):
                    rows_processed += 1
                    global_row = start_row + rows_processed
                    if global_row <= start_row:
                        pbar.update(1)
                        continue

                    url           = urls[i]
                    raw_skills_str = raw_skills_col[i]

                    # Extract and normalize skills
                    raw_skills = [s.strip() for s in raw_skills_str.split(",") if s.strip()]
                    skills = [normalize_skill(s) for s in raw_skills]
                    # Also keyword-match the joined phrase text (single pass)
                    skills += extract_skills_from_text(raw_skills_str)
                    skills = sorted(set(s for s in skills if s and len(s) > 1))

                    if len(skills) < 2:
                        pbar.update(1)
                        continue

                    # Extract title from URL
                    title_raw = _title_from_linkedin_url(url) or "unknown"
                    profile = normalize_profile(title_raw)

                    rec = make_record(
                        source="linkedin_job_skills_csv",
                        record_type="job_posting",
                        profile_raw=title_raw,
                        profile=profile,
                        skills=skills,
                        year=2024,
                        idx=total_written,
                    )
                    out_file.write(json.dumps(rec) + "\n")
                    total_written += 1
                    pbar.update(1)

                    if rows_processed % SAVE_EVERY == 0:
                        save_checkpoint(ck, {
                            "last_row": start_row + rows_processed,
                            "records_written": total_written,
                            "updated_at": datetime.now(timezone.utc).isoformat(),
                        })

    except Exception as e:
        log.error(f"[D] Error at row ~{start_row + rows_processed}: {e}\n{traceback.format_exc()}")
        save_checkpoint(ck, {
            "last_row": start_row + rows_processed,
            "records_written": total_written,
            "error": str(e),
        })
        raise
    finally:
        out_file.close()

    log.info(f"[D] ✅ Wrote {total_written} records → {out_path}")
    mark_done(ck)


# ─────────────────────────────────────────────────────────────────────────────
# ░░░░░░░░░░░░░░░░░  DATASET E — STACK OVERFLOW SURVEYS  ░░░░░░░░░░░░░░░░░░░░
# ─────────────────────────────────────────────────────────────────────────────

SURVEY_FILES = [
    (DATA_RAW / "stack-overflow-developer-survey-2023" / "survey_results_public.csv", 2023),
    (DATA_RAW / "stack-overflow-developer-survey-2024" / "survey_results_public.csv", 2024),
    (DATA_RAW / "stack-overflow-developer-survey-2025" / "survey_results_public.csv", 2025),
]


def _parse_so_skills(row: pd.Series) -> list[str]:
    """Combine all SO skill columns into one normalized skill list."""
    skills = []
    for col in SO_SKILL_COLUMNS:
        val = row.get(col)
        if pd.notna(val) and str(val).strip():
            for item in str(val).split(";"):
                s = normalize_skill(item.strip())
                if s and len(s) > 1:
                    skills.append(s)
    return sorted(set(skills))


def _parse_so_profile(row: pd.Series) -> tuple[str, str]:
    """Extract primary profile from DevType column."""
    dev_type_raw = str(row.get("DevType", "")).strip()
    if not dev_type_raw or dev_type_raw.lower() == "nan":
        return "unknown", "unknown"
    # Multi-value: take first non-'other'
    parts = [p.strip().lower() for p in dev_type_raw.split(";")]
    for part in parts:
        if part in DEVTYPE_MAP:
            return dev_type_raw.split(";")[0].strip(), DEVTYPE_MAP[part]
    # Try partial match
    for part in parts:
        for k, v in DEVTYPE_MAP.items():
            if k in part:
                return dev_type_raw.split(";")[0].strip(), v
    return dev_type_raw.split(";")[0].strip(), normalize_profile(dev_type_raw.split(";")[0].strip())


def _parse_so_years(row: pd.Series) -> int:
    """Parse YearsCodePro to integer."""
    val = str(row.get("YearsCodePro", "")).strip().lower()
    if not val or val == "nan":
        return -1
    if "less than 1" in val:
        return 0
    if "more than 50" in val:
        return 50
    try:
        return int(float(re.sub(r"[^\d.]", "", val)))
    except ValueError:
        return -1


def extract_E():
    out_path = DATA_PROC / "dataset_E.jsonl"
    ck = "dataset_E"
    ck_data = load_checkpoint(ck)

    if ck_data.get("done"):
        log.info("[E] Already done — skipping.")
        return

    years_done = set(ck_data.get("years_done", []))
    total_written = ck_data.get("records_written", 0)
    write_mode = "a" if years_done else "w"

    out_file = open(out_path, write_mode, encoding="utf-8")
    idx = total_written

    try:
        for survey_path, year in SURVEY_FILES:
            if year in years_done:
                log.info(f"[E] {year} survey already done — skipping.")
                continue
            if not survey_path.exists():
                log.warning(f"[E] Survey file not found: {survey_path}")
                years_done.add(year)
                continue

            log.info(f"[E] Processing SO survey {year}...")
            year_count = 0
            skipped = 0

            df = pd.read_csv(survey_path, dtype=str, low_memory=False)

            # Filter: only employed developers
            if "Employment" in df.columns:
                df = df[df["Employment"].fillna("").str.lower().str.contains(
                    "employed|self-employed|freelan", regex=True, na=False
                )]
            if "MainBranch" in df.columns:
                df = df[df["MainBranch"].fillna("").str.lower().str.contains(
                    "developer|code|program|professional", regex=True, na=False
                )]

            for _, row in tqdm(df.iterrows(), total=len(df), desc=f"[E] SO {year}"):
                skills = _parse_so_skills(row)
                if len(skills) < 3:
                    skipped += 1
                    continue

                profile_raw, profile = _parse_so_profile(row)

                years_exp = _parse_so_years(row)
                seniority = years_to_seniority(years_exp) if years_exp >= 0 else "unknown"

                edu_raw = str(row.get("EdLevel", "")).strip().lower()
                edu = next((v for k, v in SO_EDLEVEL_MAP.items() if k in edu_raw), "unknown")

                salary_raw = row.get("ConvertedCompYearly")
                salary = None
                if pd.notna(salary_raw):
                    salary = normalize_salary(salary_raw, "yearly")

                country = str(row.get("Country", "")).strip()
                region = country_to_region(country)

                rec = make_record(
                    source=f"stackoverflow_survey_{year}",
                    record_type="survey",
                    profile_raw=profile_raw,
                    profile=profile,
                    skills=skills,
                    seniority=seniority,
                    education_level=edu,
                    years_experience=years_exp,
                    salary_usd_annual=salary,
                    location_region=region,
                    industry="technology",
                    year=year,
                    idx=idx,
                )
                out_file.write(json.dumps(rec) + "\n")
                idx += 1
                year_count += 1

            years_done.add(year)
            total_written = idx
            save_checkpoint(ck, {
                "years_done": list(years_done),
                "records_written": total_written,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            })
            log.info(f"[E] {year}: {year_count} records written, {skipped} skipped")

    except Exception as e:
        log.error(f"[E] Error during SO surveys: {e}\n{traceback.format_exc()}")
        save_checkpoint(ck, {
            "years_done": list(years_done),
            "records_written": idx,
            "error": str(e),
        })
        raise
    finally:
        out_file.close()

    log.info(f"[E] ✅ Total {idx} records → {out_path}")
    mark_done(ck)


# ─────────────────────────────────────────────────────────────────────────────
# ░░░░░░░░░░░░░░░░░  FINAL MERGE  ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░
# ─────────────────────────────────────────────────────────────────────────────

MERGE_SOURCES = [
    DATA_PROC / "dataset_A.jsonl",
    DATA_PROC / "dataset_B.jsonl",
    DATA_PROC / "dataset_C.jsonl",
    DATA_PROC / "dataset_D.jsonl",
    DATA_PROC / "dataset_E.jsonl",
    DATA_PROC / "dataset_F_llm.jsonl",   # optional — added by extract_cv_llm.py
]


def record_hash(r: dict) -> str:
    """Dedup fingerprint: profile + sorted skills."""
    key = r.get("profile", "unknown") + "|" + ",".join(sorted(r.get("skills", [])))
    return hashlib.md5(key.encode()).hexdigest()


def final_merge():
    ck = "final_merge"
    if is_done(ck):
        log.info("[MERGE] Already done — skipping. Delete checkpoints/final_merge.json to redo.")

    out_jsonl = DATA_FINAL / "unified_dataset.jsonl"
    out_csv   = DATA_FINAL / "unified_dataset.csv"

    log.info("[MERGE] Starting final merge and deduplication...")
    seen: set[str] = set()
    total = 0
    skipped_dup = 0
    skipped_empty = 0

    CSV_FIELDS = [
        "id", "source", "record_type", "profile_raw", "profile", "profile_group",
        "skills", "seniority", "education_level", "years_experience",
        "salary_usd_annual", "location_region", "industry", "year",
        "has_salary", "has_seniority", "has_education",
    ]

    with open(out_jsonl, "w", encoding="utf-8") as jf, \
         open(out_csv,   "w", encoding="utf-8", newline="") as cf:

        writer = csv.DictWriter(cf, fieldnames=CSV_FIELDS)
        writer.writeheader()

        for src_path in MERGE_SOURCES:
            if not src_path.exists():
                log.warning(f"[MERGE] Source not found (skipping): {src_path}")
                continue

            src_count = 0
            log.info(f"[MERGE] Reading {src_path.name}...")

            with open(src_path, encoding="utf-8") as f:
                for line in tqdm(f, desc=f"  {src_path.stem}"):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    skills = r.get("skills", [])
                    if len(skills) < 2:
                        skipped_empty += 1
                        continue

                    h = record_hash(r)
                    if h in seen:
                        skipped_dup += 1
                        continue
                    seen.add(h)

                    # Write JSONL
                    jf.write(json.dumps(r) + "\n")

                    # Write CSV (flatten skills list)
                    row_csv = {**r, "skills": ";".join(r["skills"])}
                    writer.writerow({k: row_csv.get(k, "") for k in CSV_FIELDS})

                    total += 1
                    src_count += 1

            log.info(f"[MERGE]   → {src_count} unique records from {src_path.name}")

    log.info(f"[MERGE] ✅ Final dataset: {total} records")
    log.info(f"[MERGE]    Duplicates removed: {skipped_dup}")
    log.info(f"[MERGE]    Empty-skill rows removed: {skipped_empty}")
    log.info(f"[MERGE]    JSONL → {out_jsonl}")
    log.info(f"[MERGE]    CSV   → {out_csv}")

    # Write stats
    stats = {
        "total_records": total,
        "duplicates_removed": skipped_dup,
        "empty_removed": skipped_empty,
        "sources": [p.name for p in MERGE_SOURCES if p.exists()],
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    with open(DATA_FINAL / "merge_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    mark_done(ck)


# ─────────────────────────────────────────────────────────────────────────────
# ░░░░░░░░░░░░░░░░░  ENTRY POINT  ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░
# ─────────────────────────────────────────────────────────────────────────────

EXTRACTORS = {
    "A": extract_A,
    "B": extract_B,
    "C": extract_C,
    "D": extract_D,
    "E": extract_E,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Job Market AI — Data Extraction Pipeline"
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=list(EXTRACTORS.keys()),
        default=list(EXTRACTORS.keys()),
        help="Which datasets to extract (default: all)",
    )
    parser.add_argument(
        "--merge-only",
        action="store_true",
        help="Skip extraction, only run final merge",
    )
    parser.add_argument(
        "--merge",
        action="store_true",
        help="Also run final merge after extraction (default: True when running all)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip datasets that already have a 'done' checkpoint",
    )
    parser.add_argument(
        "--reset",
        nargs="+",
        metavar="DATASET",
        help="Clear checkpoint for specific dataset(s) to force re-run (e.g. --reset C D)",
    )
    args = parser.parse_args()

    # Clear requested checkpoints
    if args.reset:
        for name in args.reset:
            ck_path = CHECKPOINTS / f"dataset_{name}.json"
            if ck_path.exists():
                ck_path.unlink()
                log.info(f"Cleared checkpoint for dataset {name}")

    start_time = time.time()

    if not args.merge_only:
        for key in args.datasets:
            sep = "=" * 60
            log.info(f"\n{sep}")
            log.info(f"  DATASET {key}")
            log.info(sep)
            try:
                EXTRACTORS[key]()
            except Exception as e:
                tb = traceback.format_exc()
                log.error(f"Dataset {key} failed: {e}\n{tb}")
                log.info("Continuing with next dataset...")

    # Run merge if all datasets requested, or if --merge flag set, or --merge-only
    run_merge = args.merge_only or args.merge or (
        args.datasets == list(EXTRACTORS.keys())
    )
    if run_merge:
        sep2 = "=" * 60
        log.info(f"\n{sep2}")
        log.info("  FINAL MERGE")
        log.info(sep2)
        try:
            final_merge()
        except Exception as e:
            tb2 = traceback.format_exc()
            log.error(f"Final merge failed: {e}\n{tb2}")

    elapsed = time.time() - start_time
    mins = elapsed / 60
    log.info(f"\n✅ Pipeline complete in {mins:.1f} minutes")
rge()
        except Exception as e:
            tb2 = traceback.format_exc()
            log.error(f"Final merge failed: {e}\n{tb2}")

    elapsed = time.time() - start_time
    mins = elapsed / 60
    log.info(f"\n✅ Pipeline complete in {mins:.1f} minutes")
