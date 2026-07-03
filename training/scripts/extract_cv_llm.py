#!/usr/bin/env python3
"""
Job Market AI — Dataset F: Curriculum Vitae LLM Extraction
===========================================================
Extracts structured data from 480K unstructured CV texts using a local
Ollama instance running llama3.1:8b on GPU.

Prerequisites:
    1. Install Ollama:  https://ollama.com/download
    2. Pull model:      ollama pull llama3.1:8b
    3. Start Ollama:    ollama serve        (or it starts automatically)
    4. Install deps:    pip install pandas tqdm requests

Usage:
    python scripts/extract_cv_llm.py                   # start / resume
    python scripts/extract_cv_llm.py --workers 6       # more parallelism (GPU)
    python scripts/extract_cv_llm.py --model llama3.1:8b
    python scripts/extract_cv_llm.py --start 50000     # force start from row 50K
    python scripts/extract_cv_llm.py --dry-run 20      # test on first 20 rows

Press Ctrl+C to stop gracefully — progress is saved every 500 records.
"""

import argparse
import json
import logging
import os
import re
import signal
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

# ─────────────────────────────────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────────────────────────────────
ROOT        = Path(__file__).resolve().parent.parent
DATA_RAW    = ROOT / "data"
DATA_PROC   = ROOT / "data" / "processed"
CHECKPOINTS = ROOT / "checkpoints"

DATA_PROC.mkdir(parents=True, exist_ok=True)
CHECKPOINTS.mkdir(parents=True, exist_ok=True)

SRC_PATH    = DATA_RAW / "Curriculum Vitae.csv"
OUT_PATH    = DATA_PROC / "dataset_F_llm.jsonl"
CKPT_PATH   = CHECKPOINTS / "dataset_F_llm.json"
LOG_PATH    = ROOT / "extraction_llm.log"
FAILED_PATH = DATA_PROC / "dataset_F_failed.jsonl"   # rows LLM couldn't parse

# ─────────────────────────────────────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_PATH, encoding="utf-8"),
    ],
)
log = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# GRACEFUL SHUTDOWN
# ─────────────────────────────────────────────────────────────────────────────
_shutdown_event = threading.Event()

def _handle_signal(sig, frame):
    log.info("\n⚠️  Shutdown signal received — finishing current batch then saving...")
    _shutdown_event.set()

signal.signal(signal.SIGINT,  _handle_signal)
signal.signal(signal.SIGTERM, _handle_signal)

# ─────────────────────────────────────────────────────────────────────────────
# CHECKPOINT HELPERS
# ─────────────────────────────────────────────────────────────────────────────
_ckpt_lock = threading.Lock()

def load_checkpoint() -> dict:
    if CKPT_PATH.exists():
        with open(CKPT_PATH) as f:
            return json.load(f)
    return {"last_index": 0, "records_written": 0, "failed": 0}

def save_checkpoint(data: dict):
    with _ckpt_lock:
        tmp = CKPT_PATH.with_suffix(".tmp")
        with open(tmp, "w") as f:
            json.dump({**data, "updated_at": datetime.utcnow().isoformat()}, f)
        tmp.replace(CKPT_PATH)   # atomic replace

# ─────────────────────────────────────────────────────────────────────────────
# NORMALIZATION (subset — mirrors extract_all.py)
# ─────────────────────────────────────────────────────────────────────────────
SKILL_ALIASES = {
    "scikit learn": "scikit_learn", "sklearn": "scikit_learn",
    "scikit-learn": "scikit_learn",
    "node.js": "nodejs", "node js": "nodejs",
    "react.js": "react", "reactjs": "react",
    "google cloud": "gcp", "google cloud platform": "gcp",
    "amazon web services": "aws",
    "microsoft azure": "azure",
    "power bi": "power_bi", "powerbi": "power_bi",
    "ci/cd": "ci_cd", "cicd": "ci_cd",
    "machine learning": "machine_learning",
    "deep learning": "deep_learning",
    "natural language processing": "nlp",
    "computer vision": "computer_vision",
    "hugging face": "huggingface",
    "github actions": "github_actions",
    "c++": "cpp", "c#": "csharp",
    "ms sql": "mssql", "microsoft sql server": "mssql",
    "apache spark": "spark",
}

CATEGORY_TO_PROFILE = {
    "Data Science": "data_scientist",
    "Java Developer": "backend_developer",
    "Python Developer": "backend_developer",
    "Web Designing": "ui_designer",
    "HR": "hr_manager",
    "Advocate": "legal",
    "Arts": "creative_director",
    "Mechanical Engineer": "mechanical_engineer",
    "Accountant": "accountant",
    "Sales": "sales_manager",
    "Health and fitness": "healthcare_specialist",
    "Civil Engineer": "civil_engineer",
    "Business Analyst": "business_analyst",
    "SAP Developer": "backend_developer",
    "Automation Testing": "qa_engineer",
    "Electrical Engineering": "electrical_engineer",
    "Operations Manager": "operations_manager",
    "Chef": "chef",
    "DevOps Engineer": "devops_engineer",
    "Network Security Engineer": "security_engineer",
    "PMO": "project_manager",
    "Database": "data_engineer",
    "Hadoop": "data_engineer",
    "ETL Developer": "data_engineer",
    "DotNet Developer": "backend_developer",
    "Blockchain": "blockchain_developer",
    "Testing": "qa_engineer",
    "Mechanical": "mechanical_engineer",
    "Digital Media": "digital_marketer",
    "Public Relations": "pr_specialist",
}

PROFILE_TO_GROUP = {
    "data_scientist": "data_ai", "ml_engineer": "data_ai",
    "data_engineer": "data_ai", "data_analyst": "data_ai",
    "mlops_engineer": "data_ai", "ai_researcher": "data_ai",
    "nlp_engineer": "data_ai", "cv_engineer": "data_ai",
    "backend_developer": "software", "frontend_developer": "software",
    "fullstack_developer": "software", "mobile_developer": "software",
    "devops_engineer": "software", "cloud_architect": "software",
    "security_engineer": "software", "qa_engineer": "software",
    "blockchain_developer": "software",
    "product_manager": "product", "ux_designer": "design", "ui_designer": "design",
    "digital_marketer": "marketing", "marketing_manager": "marketing",
    "financial_analyst": "finance", "accountant": "finance",
    "business_analyst": "business", "sales_manager": "business",
    "operations_manager": "operations", "hr_manager": "hr",
    "project_manager": "management", "tech_lead": "management",
    "mechanical_engineer": "engineering", "electrical_engineer": "engineering",
    "civil_engineer": "engineering",
}

KEYWORD_SKILLS = {
    "python", "java", "javascript", "typescript", "sql", "r", "scala",
    "cpp", "csharp", "golang", "rust", "swift", "kotlin", "php", "bash",
    "spark", "hadoop", "kafka", "airflow", "dbt", "pandas", "numpy",
    "scikit_learn", "tensorflow", "pytorch", "keras", "xgboost",
    "huggingface", "nlp", "deep_learning", "machine_learning", "statistics",
    "aws", "azure", "gcp", "docker", "kubernetes", "terraform", "linux",
    "postgresql", "mysql", "mongodb", "redis", "elasticsearch", "snowflake",
    "bigquery", "redshift", "cassandra", "mssql",
    "tableau", "power_bi", "matplotlib", "plotly", "excel",
    "react", "angular", "vue", "nodejs", "django", "flask", "fastapi",
    "spring_boot", "rest", "html", "css",
    "mlflow", "git", "jupyter", "agile", "scrum", "jira",
    "cybersecurity", "penetration_testing", "sap", "salesforce",
}


def normalize_skill(s: str) -> str:
    if not isinstance(s, str):
        return ""
    s = s.strip().lower()
    s = SKILL_ALIASES.get(s, s)
    s = re.sub(r"\s+", "_", s)
    s = re.sub(r"[^a-z0-9_]", "", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s


def keyword_extract(text: str) -> list[str]:
    """Fast fallback: keyword scan of text."""
    if not isinstance(text, str):
        return []
    t = text.lower()
    for alias, canon in SKILL_ALIASES.items():
        t = t.replace(alias, canon)
    found = set()
    for skill in KEYWORD_SKILLS:
        if re.search(r"\b" + re.escape(skill) + r"\b", t):
            found.add(skill)
    return sorted(found)


def normalize_profile_from_category(category: str) -> str:
    if not isinstance(category, str):
        return "unknown"
    direct = CATEGORY_TO_PROFILE.get(category.strip())
    if direct:
        return direct
    slug = re.sub(r"[^a-z0-9]+", "_", category.strip().lower()).strip("_")
    return slug or "unknown"


def get_profile_group(profile: str) -> str:
    return PROFILE_TO_GROUP.get(profile, "other")


# ─────────────────────────────────────────────────────────────────────────────
# OLLAMA LLM CLIENT
# ─────────────────────────────────────────────────────────────────────────────
SYSTEM_PROMPT = (
    "You are a structured data extractor for CVs and resumes. "
    "Extract information and respond ONLY with valid JSON — no markdown, "
    "no explanation, no extra text. If a field cannot be reliably determined "
    "from the text, use null."
)

USER_TEMPLATE = """\
Extract from this resume. Respond ONLY with JSON matching this exact schema:
{{
  "skills": ["list", "of", "technical_and_professional_skills"],
  "education_level": "none|high_school|bachelor|master|phd|bootcamp|unknown",
  "years_experience": <integer_or_null>,
  "seniority": "junior|mid|senior|lead|unknown",
  "location_region": "north_america|europe|asia|latam|africa|oceania|unknown"
}}

Rules:
- skills: lowercase, underscores instead of spaces, be specific (e.g. "pytorch" not "deep learning frameworks")
- Return at least 2 skills or return null for skills field
- years_experience: extract from text ("5 years", "decade" → 10), null if unclear

Resume:
{resume}
"""

RESUME_CHAR_LIMIT = 2500   # truncate long resumes to save tokens


def call_ollama(
    resume_text: str,
    model: str,
    ollama_url: str,
    timeout: int = 90,
    retries: int = 3,
) -> dict | None:
    """
    Call Ollama API and return parsed JSON dict, or None on failure.
    Includes exponential backoff retry.
    """
    prompt = USER_TEMPLATE.format(resume=resume_text[:RESUME_CHAR_LIMIT])
    payload = {
        "model": model,
        "system": SYSTEM_PROMPT,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0,
            "num_predict": 400,
            "stop": ["\n\n\n"],
        },
    }

    for attempt in range(retries):
        try:
            resp = requests.post(
                f"{ollama_url}/api/generate",
                json=payload,
                timeout=timeout,
            )
            resp.raise_for_status()
            raw = resp.json().get("response", "").strip()

            # Strip markdown code fences if present
            raw = re.sub(r"^```(?:json)?\s*", "", raw)
            raw = re.sub(r"\s*```$", "", raw)

            # Find JSON object in response
            m = re.search(r"\{.*\}", raw, re.DOTALL)
            if not m:
                raise ValueError("No JSON object found in response")

            return json.loads(m.group())

        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
            wait = 2 ** attempt
            log.debug(f"Ollama connection error (attempt {attempt+1}): {e}. Retrying in {wait}s...")
            time.sleep(wait)
        except json.JSONDecodeError as e:
            log.debug(f"JSON parse error (attempt {attempt+1}): {e}")
            if attempt < retries - 1:
                time.sleep(1)
        except Exception as e:
            log.debug(f"Unexpected error (attempt {attempt+1}): {e}")
            if attempt < retries - 1:
                time.sleep(2 ** attempt)

    return None


# ─────────────────────────────────────────────────────────────────────────────
# RECORD BUILDER
# ─────────────────────────────────────────────────────────────────────────────
SENIORITY_VALID = {"junior", "mid", "senior", "lead", "unknown"}
EDLEVEL_VALID   = {"none", "high_school", "bachelor", "master", "phd", "bootcamp", "unknown"}
REGION_VALID    = {"north_america", "europe", "asia", "latam", "africa", "oceania", "unknown"}


def build_record(
    row_idx: int,
    category: str,
    resume_text: str,
    llm_result: dict | None,
) -> dict | None:
    """
    Combine LLM output with rule-based fallbacks to build a final record.
    Returns None if no skills can be extracted.
    """
    profile = normalize_profile_from_category(category)

    if llm_result:
        # Normalize LLM-returned skills
        raw_skills = llm_result.get("skills") or []
        if isinstance(raw_skills, list):
            skills = [normalize_skill(s) for s in raw_skills if isinstance(s, str)]
            skills = [s for s in skills if s and len(s) > 1]
        else:
            skills = []

        # Fallback: keyword scan if LLM returned too few
        if len(skills) < 2:
            skills = keyword_extract(resume_text)

        seniority = str(llm_result.get("seniority") or "unknown").lower()
        if seniority not in SENIORITY_VALID:
            seniority = "unknown"

        edu = str(llm_result.get("education_level") or "unknown").lower()
        if edu not in EDLEVEL_VALID:
            edu = "unknown"

        years_raw = llm_result.get("years_experience")
        try:
            years_exp = int(years_raw) if years_raw is not None else -1
        except (TypeError, ValueError):
            years_exp = -1

        region = str(llm_result.get("location_region") or "unknown").lower()
        if region not in REGION_VALID:
            region = "unknown"

    else:
        # Pure keyword fallback when LLM fails completely
        skills = keyword_extract(resume_text)
        seniority = "unknown"
        edu = "unknown"
        years_exp = -1
        region = "unknown"

    if len(skills) < 2:
        return None  # discard — no useful signal

    return {
        "id": f"F_CV_{row_idx:07d}",
        "source": "curriculum_vitae_kaggle",
        "record_type": "cv",
        "profile_raw": str(category).strip(),
        "profile": profile,
        "profile_group": get_profile_group(profile),
        "skills": sorted(set(skills)),
        "seniority": seniority,
        "education_level": edu,
        "years_experience": years_exp,
        "salary_usd_annual": None,
        "location_region": region,
        "industry": "unknown",
        "year": 2023,
        "has_salary": False,
        "has_seniority": seniority != "unknown",
        "has_education": edu != "unknown",
    }


# ─────────────────────────────────────────────────────────────────────────────
# WORKER FUNCTION
# ─────────────────────────────────────────────────────────────────────────────

def process_row(args: tuple) -> tuple[int, dict | None, bool]:
    """
    Worker: process one CSV row.
    Returns (row_idx, record_or_None, used_llm).
    """
    row_idx, category, resume_text, model, ollama_url, use_llm, timeout = args

    if _shutdown_event.is_set():
        return row_idx, None, False

    # Fast pre-check: is the resume too short to be useful?
    if not isinstance(resume_text, str) or len(resume_text.strip()) < 50:
        return row_idx, None, False

    llm_result = None
    used_llm = False

    if use_llm:
        # Quick keyword pre-scan: if we already find >6 skills, skip LLM
        fast_skills = keyword_extract(resume_text)
        if len(fast_skills) >= 7:
            record = build_record(row_idx, category, resume_text, None)
            return row_idx, record, False
        # Otherwise call LLM
        llm_result = call_ollama(resume_text, model, ollama_url, timeout=timeout)
        used_llm = True

    record = build_record(row_idx, category, resume_text, llm_result)
    return row_idx, record, used_llm


# ─────────────────────────────────────────────────────────────────────────────
# GPU CHECK
# ─────────────────────────────────────────────────────────────────────────────

def check_ollama_gpu(ollama_url: str, model: str) -> bool:
    """Send a tiny test request and check if GPU is used (via model info)."""
    try:
        resp = requests.get(f"{ollama_url}/api/tags", timeout=10)
        resp.raise_for_status()
        models = [m["name"] for m in resp.json().get("models", [])]
        if not any(model.split(":")[0] in m for m in models):
            log.warning(f"Model '{model}' not found in Ollama. Run: ollama pull {model}")
            return False
        log.info(f"✅ Ollama is running. Model '{model}' available.")

        # Check GPU via /api/show
        show_resp = requests.post(
            f"{ollama_url}/api/show",
            json={"name": model},
            timeout=10,
        )
        if show_resp.ok:
            info = show_resp.json()
            details = json.dumps(info).lower()
            if "gpu" in details or "cuda" in details or "metal" in details:
                log.info("✅ GPU acceleration detected.")
            else:
                log.warning(
                    "⚠️  GPU not detected in Ollama model info. "
                    "Processing will be slow on CPU. "
                    "Make sure Ollama has CUDA/Metal support installed."
                )
        return True
    except requests.exceptions.ConnectionError:
        log.error(
            f"❌ Cannot connect to Ollama at {ollama_url}. "
            "Make sure Ollama is running: `ollama serve`"
        )
        return False


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Extract structured data from Curriculum Vitae.csv using Ollama LLM"
    )
    parser.add_argument("--model",     default="llama3.1:8b",           help="Ollama model name")
    parser.add_argument("--url",       default="http://localhost:11434", help="Ollama server URL")
    parser.add_argument("--workers",   type=int, default=4,             help="Parallel threads")
    parser.add_argument("--timeout",   type=int, default=90,            help="Seconds per LLM call")
    parser.add_argument("--save-every",type=int, default=500,           help="Checkpoint every N records")
    parser.add_argument("--start",     type=int, default=None,          help="Force start from this row index")
    parser.add_argument("--limit",     type=int, default=None,          help="Process at most N rows (for testing)")
    parser.add_argument("--dry-run",   type=int, default=None,          metavar="N",
                        help="Test on first N rows without writing output")
    parser.add_argument("--no-llm",    action="store_true",
                        help="Skip LLM calls, use keyword matching only (fast, less accurate)")
    parser.add_argument("--reset",     action="store_true",
                        help="Ignore existing checkpoint and start from scratch")
    args = parser.parse_args()

    # ── Startup checks ──────────────────────────────────────────────────────
    if not SRC_PATH.exists():
        log.error(f"Source file not found: {SRC_PATH}")
        sys.exit(1)

    use_llm = not args.no_llm
    if use_llm:
        if not check_ollama_gpu(args.url, args.model):
            log.error("Ollama not ready. Use --no-llm for keyword-only extraction.")
            sys.exit(1)
    else:
        log.info("Running in keyword-only mode (--no-llm). Fast but less accurate.")

    # ── Load checkpoint ──────────────────────────────────────────────────────
    if args.reset and CKPT_PATH.exists():
        CKPT_PATH.unlink()
        log.info("Checkpoint cleared.")

    ckpt = load_checkpoint()
    start_idx     = args.start if args.start is not None else ckpt.get("last_index", 0)
    records_written = ckpt.get("records_written", 0)
    failed_count  = ckpt.get("failed", 0)

    dry_run = args.dry_run is not None
    if dry_run:
        log.info(f"🧪 DRY RUN — processing first {args.dry_run} rows, no file output.")
        start_idx = 0

    log.info(f"Resuming from row {start_idx} ({records_written} records already written)")

    # ── Load CSV ─────────────────────────────────────────────────────────────
    log.info(f"Loading {SRC_PATH.name}...")
    df = pd.read_csv(SRC_PATH, dtype=str)
    total_rows = len(df)
    log.info(f"Total rows in CSV: {total_rows:,}")

    # Apply range limits
    end_idx = total_rows
    if args.dry_run:
        end_idx = args.dry_run
    elif args.limit:
        end_idx = min(start_idx + args.limit, total_rows)

    df_slice = df.iloc[start_idx:end_idx]
    log.info(f"Processing rows {start_idx:,} → {end_idx:,} ({len(df_slice):,} rows)")

    # ── Open output files ────────────────────────────────────────────────────
    write_mode = "a" if (start_idx > 0 and not dry_run) else "w"
    out_file    = None if dry_run else open(OUT_PATH,    write_mode, encoding="utf-8")
    failed_file = None if dry_run else open(FAILED_PATH, write_mode, encoding="utf-8")

    # ── Progress tracking ────────────────────────────────────────────────────
    llm_calls    = 0
    keyword_only = 0
    discarded    = 0
    pbar = tqdm(total=len(df_slice), desc="CV extraction", unit="cvs")

    # Build task list
    tasks = [
        (
            start_idx + i,
            row["Category"],
            row["Resume"],
            args.model,
            args.url,
            use_llm,
            args.timeout,
        )
        for i, (_, row) in enumerate(df_slice.iterrows())
    ]

    pending_records: list[dict] = []

    def flush_pending():
        """Write pending records to file and update checkpoint."""
        nonlocal records_written
        if dry_run or not pending_records:
            return
        for rec in pending_records:
            out_file.write(json.dumps(rec) + "\n")
        out_file.flush()
        records_written += len(pending_records)
        pending_records.clear()
        save_checkpoint({
            "last_index": start_idx + pbar.n,
            "records_written": records_written,
            "failed": failed_count,
        })

    try:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(process_row, task): task[0] for task in tasks}

            for future in as_completed(futures):
                if _shutdown_event.is_set():
                    # Cancel remaining futures
                    for f in futures:
                        f.cancel()
                    break

                try:
                    row_idx, record, used_llm = future.result()
                except Exception as e:
                    log.warning(f"Worker exception: {e}")
                    discarded += 1
                    pbar.update(1)
                    continue

                if record:
                    if dry_run:
                        print(json.dumps(record, indent=2))
                    else:
                        pending_records.append(record)
                    if used_llm:
                        llm_calls += 1
                    else:
                        keyword_only += 1
                else:
                    discarded += 1
                    if not dry_run and not used_llm:
                        # Log rows that keyword extraction also failed on
                        task = tasks[row_idx - start_idx]
                        failed_file.write(json.dumps({
                            "row_idx": row_idx,
                            "category": str(task[1]),
                            "resume_snippet": str(task[2])[:200],
                        }) + "\n")
                        failed_count += 1

                pbar.update(1)
                pbar.set_postfix({
                    "written": records_written + len(pending_records),
                    "llm": llm_calls,
                    "kw": keyword_only,
                    "skip": discarded,
                })

                # Periodic save
                if (pbar.n % args.save_every) == 0 and pbar.n > 0:
                    flush_pending()

    finally:
        pbar.close()
        flush_pending()   # final flush
        if out_file:
            out_file.close()
        if failed_file:
            failed_file.close()

    # ── Final summary ────────────────────────────────────────────────────────
    total_done = start_idx + len(df_slice)
    remaining  = total_rows - total_done

    log.info("\n" + "="*60)
    log.info("EXTRACTION COMPLETE" if remaining == 0 else f"STOPPED — {remaining:,} rows remaining")
    log.info(f"  Records written this run : {records_written - ckpt.get('records_written', 0):,}")
    log.info(f"  Total records in file    : {records_written:,}")
    log.info(f"  LLM extractions          : {llm_calls:,}")
    log.info(f"  Keyword-only fallbacks   : {keyword_only:,}")
    log.info(f"  Discarded (no skills)    : {discarded:,}")
    log.info(f"  Failed rows logged to    : {FAILED_PATH}")
    log.info("="*60)

    if remaining == 0:
        log.info("✅ Dataset F complete. Run extract_all.py --merge to build final dataset.")
    else:
        log.info(f"▶️  Resume by running: python scripts/extract_cv_llm.py")
        log.info(f"   (will continue from row {total_done:,})")


if __name__ == "__main__":
    main()
