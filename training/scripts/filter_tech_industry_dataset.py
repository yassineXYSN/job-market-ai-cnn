#!/usr/bin/env python3
"""
Build a tech-industry-only training dataset from the merged JSONL corpus.

Example:
  python scripts/filter_tech_industry_dataset.py ^
      --input data/final/unified_dataset.jsonl ^
      --output data/final/unified_dataset_tech.jsonl ^
      --stats data/final/unified_dataset_tech_stats.json
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.tech_filter import ESCOReference, TechIndustryCleaner


CSV_FIELDS = [
    "id",
    "source",
    "record_type",
    "profile_raw",
    "profile",
    "profile_group",
    "skills",
    "seniority",
    "education_level",
    "years_experience",
    "salary_usd_annual",
    "location_region",
    "industry",
    "year",
    "has_salary",
    "has_seniority",
    "has_education",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Filter merged dataset to tech-industry rows")
    parser.add_argument("--input", required=True, help="Input merged JSONL dataset")
    parser.add_argument("--output", required=True, help="Output filtered JSONL path")
    parser.add_argument("--stats", required=True, help="Output stats JSON path")
    parser.add_argument(
        "--csv-output",
        default=None,
        help="Optional CSV output path (defaults to output path with .csv suffix)",
    )
    parser.add_argument(
        "--esco-cache",
        default=None,
        help="Optional local ESCO cache JSON path used as an offline reference layer",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional max number of input rows to process (useful for quick validation)",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=50000,
        help="Print progress every N processed rows",
    )
    return parser.parse_args()


def top_counter(counter: Counter, n: int = 50) -> list[dict]:
    return [{"value": key, "count": value} for key, value in counter.most_common(n)]


def main():
    args = parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    stats_path = Path(args.stats)
    csv_path = Path(args.csv_output) if args.csv_output else output_path.with_suffix(".csv")
    esco_cache = Path(args.esco_cache) if args.esco_cache else None

    if not input_path.exists():
        raise FileNotFoundError(f"Input dataset not found: {input_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.parent.mkdir(parents=True, exist_ok=True)

    cleaner = TechIndustryCleaner(esco_reference=ESCOReference.load(esco_cache))

    source_total = Counter()
    source_kept = Counter()
    decision_counts = Counter()
    kept_skill_counts = Counter()
    dropped_skill_counts = Counter()
    kept_profile_counts = Counter()

    processed = 0
    kept = 0

    print(f"[filter] Input : {input_path}")
    print(f"[filter] JSONL : {output_path}")
    print(f"[filter] CSV   : {csv_path}")
    print(f"[filter] Stats : {stats_path}")
    if cleaner.esco_reference.loaded:
        print(
            "[filter] ESCO  : "
            f"{cleaner.esco_reference.source_path} "
            f"(skills={len(cleaner.esco_reference.skill_terms)}, "
            f"occupations={len(cleaner.esco_reference.occupation_terms)})"
        )
    else:
        print("[filter] ESCO  : no local cache found, using heuristic-only mode")

    with (
        input_path.open(encoding="utf-8") as src,
        output_path.open("w", encoding="utf-8") as out_jsonl,
        csv_path.open("w", encoding="utf-8", newline="") as out_csv,
    ):
        writer = csv.DictWriter(out_csv, fieldnames=CSV_FIELDS)
        writer.writeheader()

        for line in src:
            if args.limit is not None and processed >= args.limit:
                break

            line = line.strip()
            if not line:
                continue

            record = json.loads(line)
            processed += 1

            source = str(record.get("source", "unknown") or "unknown")
            source_total[source] += 1

            result = cleaner.clean_record(record)
            decision_counts[result.decision] += 1

            for skill in result.removed_skills:
                dropped_skill_counts[skill] += 1

            if result.kept and result.record is not None:
                kept += 1
                source_kept[source] += 1
                kept_profile_counts[str(result.record.get("profile", "unknown"))] += 1
                kept_skill_counts.update(result.cleaned_skills)

                out_jsonl.write(json.dumps(result.record, ensure_ascii=False) + "\n")
                row = {**result.record, "skills": ";".join(result.record.get("skills", []))}
                writer.writerow({field: row.get(field, "") for field in CSV_FIELDS})

            if args.progress_every > 0 and processed % args.progress_every == 0:
                pct = 100.0 * kept / max(processed, 1)
                print(f"[filter] Processed {processed:,} rows | kept {kept:,} ({pct:.1f}%)")

    by_source = {}
    for source, total in source_total.items():
        kept_count = source_kept[source]
        by_source[source] = {
            "total": total,
            "kept": kept_count,
            "dropped": total - kept_count,
            "retention_rate": round(kept_count / max(total, 1), 4),
        }

    stats = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "input_path": str(input_path),
        "output_jsonl_path": str(output_path),
        "output_csv_path": str(csv_path),
        "esco_reference": {
            "loaded": cleaner.esco_reference.loaded,
            "source_path": cleaner.esco_reference.source_path,
            "skill_terms": len(cleaner.esco_reference.skill_terms),
            "occupation_terms": len(cleaner.esco_reference.occupation_terms),
        },
        "total_records": processed,
        "kept_records": kept,
        "dropped_records": processed - kept,
        "retention_rate": round(kept / max(processed, 1), 4),
        "decision_counts": dict(decision_counts),
        "explicit_vs_inferred": {
            "explicit_tech_industry": decision_counts["explicit_tech_industry"],
            "conditional_tech_industry": decision_counts["conditional_tech_industry"],
            "inferred_tech_industry": decision_counts["inferred_tech_industry"],
        },
        "by_source": by_source,
        "top_kept_skills": top_counter(kept_skill_counts),
        "top_dropped_skills": top_counter(dropped_skill_counts),
        "retained_profiles": top_counter(kept_profile_counts),
    }

    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[filter] Done. Kept {kept:,}/{processed:,} rows ({100.0 * kept / max(processed, 1):.1f}%).")


if __name__ == "__main__":
    main()
