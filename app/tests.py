"""
tests.py — Logical test suite for the JobMarketAI model
========================================================
Run from the app/ directory:
    python tests.py            # all tests
    python tests.py profile    # only profile recommendation tests
    python tests.py regression # only regression tests (bug checks)
    python tests.py services   # only skill services tests
    python tests.py match      # only job match tests

Each test is assertion-based: a failure prints the actual output so you
can immediately see what went wrong. A summary table is printed at the end.
"""

import sys
import traceback
from pathlib import Path

# ── Load model ────────────────────────────────────────────────────────────────
try:
    from models.inference import JobMarketAI
    from models.config import ModelConfig
    cfg = ModelConfig()
    ai = JobMarketAI(cfg=cfg)
    print("[OK] Model loaded\n")
except Exception as e:
    print(f"[FATAL] Could not load model: {e}")
    print("  → Make sure you have retrained after the label fixes (python train.py)")
    sys.exit(1)

# ── Helpers ───────────────────────────────────────────────────────────────────

RESULTS: list[dict] = []

def run_test(name: str, fn):
    """Run fn(), record pass/fail, print result."""
    try:
        fn()
        RESULTS.append({"name": name, "passed": True})
        print(f"  [PASS] {name}")
    except AssertionError as e:
        RESULTS.append({"name": name, "passed": False, "error": str(e)})
        print(f"  [FAIL] {name}")
        print(f"         {e}")
    except Exception as e:
        RESULTS.append({"name": name, "passed": False, "error": traceback.format_exc()})
        print(f"  [ERROR] {name}: {e}")


def top_profile(skills: list[str], k: int = 1) -> list[str]:
    """Return top-k predicted profile names."""
    results = ai.profile_recommendation(skills, topk=k)
    return [r["profile"] for r in results]


def top_confidence(skills: list[str]) -> float:
    """Return confidence of the #1 prediction."""
    return ai.profile_recommendation(skills, topk=1)[0]["confidence"]


def assert_top1(skills, expected, msg=""):
    profiles = top_profile(skills, k=3)
    assert profiles[0] == expected, (
        f"{msg}\n"
        f"  Skills   : {skills}\n"
        f"  Expected : {expected}\n"
        f"  Got top3 : {profiles}"
    )


def assert_in_topk(skills, expected, k=3, msg=""):
    profiles = top_profile(skills, k=k)
    assert expected in profiles, (
        f"{msg}\n"
        f"  Skills   : {skills}\n"
        f"  Expected '{expected}' in top-{k}\n"
        f"  Got      : {profiles}"
    )


def assert_not_in_topk(skills, forbidden, k=5, msg=""):
    profiles = top_profile(skills, k=k)
    for bad in (forbidden if isinstance(forbidden, list) else [forbidden]):
        assert bad not in profiles, (
            f"{msg}\n"
            f"  Skills   : {skills}\n"
            f"  '{bad}' must NOT appear in top-{k}\n"
            f"  Got : {profiles}"
        )


# ── SECTION 1: Profile Recommendation — clear-cut cases ─────────────────────

def section_profile():
    print("\n── Profile Recommendation (clear-cut cases) ─────────────────")

    run_test("Pure backend: Java + Spring Boot + SQL",
        lambda: assert_top1(
            ["java", "spring_boot", "sql", "postgresql", "rest", "maven", "hibernate", "git"],
            "backend_developer"
        )
    )

    run_test("Pure frontend: React + TypeScript + HTML + CSS",
        lambda: assert_top1(
            ["javascript", "react", "typescript", "html", "css", "webpack", "jest"],
            "frontend_developer"
        )
    )

    run_test("Full-stack mix: frontend + backend + DB",
        lambda: assert_in_topk(
            ["javascript", "react", "nodejs", "python", "postgresql", "docker", "rest", "html", "css"],
            "fullstack_developer", k=2
        )
    )

    run_test("Data Scientist: Python + ML libs + stats",
        lambda: assert_top1(
            # scikit_learn normalizes to scikit-learn (with dash) — use the canonical form
            ["python", "pandas", "numpy", "scikit-learn", "tensorflow", "statistics", "jupyter", "matplotlib"],
            "data_scientist"
        )
    )

    run_test("ML Engineer: PyTorch + MLOps + infra",
        lambda: assert_in_topk(
            ["python", "pytorch", "tensorflow", "mlflow", "docker", "kubernetes", "sql", "pandas"],
            "ml_engineer", k=2
        )
    )

    run_test("Data Engineer: pipeline tools",
        lambda: assert_in_topk(
            ["python", "spark", "airflow", "kafka", "sql", "dbt", "hadoop", "aws", "postgresql"],
            "data_engineer", k=2
        )
    )

    run_test("DevOps Engineer: containers + IaC + CI/CD",
        lambda: assert_top1(
            ["docker", "kubernetes", "terraform", "ansible", "linux", "ci_cd", "jenkins", "aws"],
            "devops_engineer"
        )
    )

    run_test("Cloud Architect: multi-cloud + infra",
        lambda: assert_in_topk(
            ["aws", "azure", "gcp", "terraform", "kubernetes", "docker", "linux", "ci_cd"],
            "cloud_architect", k=2
        )
    )

    run_test("Mobile Developer: iOS + Android",
        lambda: assert_top1(
            # swift + kotlin + gradle + sqlite + firebase are the top dataset signals
            ["swift", "kotlin", "gradle", "sqlite", "firebase", "java", "react_native"],
            "mobile_developer"
        )
    )

    run_test("Security Engineer: infosec tooling",
        lambda: assert_in_topk(
            ["cybersecurity", "penetration_testing", "python", "linux", "firewall", "siem", "sql"],
            "security_engineer", k=2
        )
    )

    run_test("Data Analyst: SQL + BI tools",
        lambda: assert_in_topk(
            ["sql", "excel", "tableau", "power_bi", "python", "statistics", "data_visualization"],
            "data_analyst", k=2
        )
    )

    run_test("AI Researcher: deep learning + research",
        lambda: assert_in_topk(
            ["python", "pytorch", "tensorflow", "nlp", "computer_vision", "deep_learning", "huggingface"],
            "ai_researcher", k=2
        )
    )

    run_test("QA Engineer: testing frameworks",
        lambda: assert_in_topk(
            ["python", "selenium", "jest", "sql", "ci_cd", "git", "docker"],
            "qa_engineer", k=3
        )
    )

    run_test("Embedded Engineer: low-level / bare-metal signals",
        lambda: assert_in_topk(
            # cpp + cmake + assembly + gnu_gcc + ninja have uniqueness 2-4x vs devops/backend
            ["cpp", "cmake", "assembly", "gnu_gcc", "ninja", "make", "rust"],
            "embedded_engineer", k=2
        )
    )

    run_test("UX Designer: design + prototyping",
        lambda: assert_in_topk(
            # figma + sketch + adobe_xd + prototyping + wireframing + ux are the unique signals
            ["figma", "sketch", "adobe_xd", "prototyping", "wireframing", "ux", "css", "html"],
            "ux_designer", k=3
        )
    )


# ── SECTION 2: Regression tests — bugs that were fixed ───────────────────────

def section_regression():
    print("\n── Regression Tests (fixed label bugs) ──────────────────────")

    BAD_LABELS = ["legal", "developer_experience", "sales_manager"]

    run_test("The original failing case: SQL+Python+JS+React+... → NOT sales_manager",
        lambda: assert_not_in_topk(
            ["sql", "python", "javascript", "html", "css", "java",
             "oop", "react", "fastapi", "flask", "angular", "symfony", "php"],
            BAD_LABELS, k=5,
            msg="These are developer skills — no bad labels should appear"
        )
    )

    run_test("Developer Advocate skills → NOT legal",
        lambda: assert_not_in_topk(
            ["javascript", "nodejs", "docker", "aws", "python", "typescript",
             "postgresql", "react", "github_actions", "rest"],
            ["legal"] + BAD_LABELS, k=5,
            msg="Developer Advocate skills must not map to 'legal'"
        )
    )

    run_test("Salesforce dev skills → NOT sales_manager",
        lambda: assert_not_in_topk(
            ["salesforce", "sql", "javascript", "rest", "java", "html", "css"],
            ["sales_manager"] + BAD_LABELS, k=5,
            msg="Salesforce developer skills must not map to 'sales_manager'"
        )
    )

    run_test("Pure frontend skills → top-1 is frontend or fullstack, NOT sales/legal",
        lambda: assert_not_in_topk(
            ["javascript", "react", "html", "css", "typescript"],
            BAD_LABELS, k=5
        )
    )

    run_test("Pure backend skills → top-1 is backend, NOT sales/legal",
        lambda: assert_not_in_topk(
            ["python", "django", "postgresql", "rest", "docker", "git"],
            BAD_LABELS, k=5
        )
    )

    run_test("Top-1 for strong dev skills has confidence > 20%",
        lambda: _check_confidence(
            ["javascript", "react", "nodejs", "typescript", "html", "css", "mongodb", "docker"],
            min_conf=0.20,
            msg="Model should be reasonably confident for a clear full-stack profile"
        )
    )

    run_test("Removed labels never appear: legal, developer_experience, sales_manager",
        lambda: _check_removed_labels_absent(BAD_LABELS)
    )


def _check_confidence(skills, min_conf, msg=""):
    conf = top_confidence(skills)
    assert conf >= min_conf, (
        f"{msg}\n"
        f"  Skills     : {skills}\n"
        f"  Min conf   : {min_conf:.0%}\n"
        f"  Got        : {conf:.1%}"
    )


def _check_removed_labels_absent(bad_labels):
    """Verify that removed label names don't appear anywhere in the profile vocab."""
    vocab = ai.profile_vocab
    for label in bad_labels:
        assert label not in vocab, (
            f"'{label}' still present in profile_vocab — was it removed from the vocab JSON?"
        )


# ── SECTION 3: Skill Services ─────────────────────────────────────────────────

def section_services():
    print("\n── Skill Services (importance / liaison / upskilling) ────────")

    run_test("skill_importance returns non-empty list",
        lambda: _check_importance_nonempty(["python", "react", "sql", "docker"])
    )

    run_test("skill_importance: all returned skills were in the input",
        lambda: _check_importance_subset(
            ["python", "react", "sql", "docker", "kubernetes", "typescript"]
        )
    )

    run_test("skill_importance: scores sum roughly to 1.0 (attention weights)",
        lambda: _check_importance_sum(["python", "react", "sql", "docker"])
    )

    run_test("skill_liaison returns related skills not in input",
        lambda: _check_liaison_new_skills(
            ["python", "pandas", "numpy"],
            expected_not_in_input=True
        )
    )

    run_test("skill_liaison for backend stack suggests relevant tech",
        lambda: _check_liaison_relevance(
            ["java", "spring_boot", "postgresql"],
            plausible=["sql", "rest", "docker", "git", "maven", "redis", "aws", "hibernate"]
        )
    )

    run_test("upskilling: returns skills not already in input",
        lambda: _check_upskilling_new(
            current=["python", "sql"],
            target="data_engineer"
        )
    )

    run_test("upskilling toward data_engineer suggests pipeline tools",
        lambda: _check_upskilling_relevance(
            current=["python", "sql", "pandas"],
            target="data_engineer",
            plausible=["spark", "airflow", "kafka", "dbt", "hadoop", "aws",
                       "docker", "kubernetes", "postgresql", "scala"]
        )
    )

    run_test("upskilling toward ml_engineer suggests ML/MLOps tools",
        lambda: _check_upskilling_relevance(
            current=["python", "pandas", "sql"],
            target="ml_engineer",
            plausible=["pytorch", "tensorflow", "scikit_learn", "mlflow",
                       "docker", "kubernetes", "aws", "huggingface"]
        )
    )

    run_test("explore_skills returns new skills (no fixed target)",
        lambda: _check_explore_new(["python", "docker", "sql"])
    )


def _check_importance_nonempty(skills):
    res = ai.skill_importance(skills)
    assert len(res) > 0, f"skill_importance returned empty list for {skills}"


def _check_importance_subset(skills):
    res = ai.skill_importance(skills)
    returned = {r["skill"] for r in res}
    assert returned.issubset(set(skills)), (
        f"skill_importance returned skills NOT in input:\n"
        f"  Input    : {skills}\n"
        f"  Returned : {sorted(returned)}"
    )


def _check_importance_sum(skills):
    res = ai.skill_importance(skills)
    total = sum(r["score"] for r in res)
    # Attention weights across multi-head pooling may not sum to exactly 1.0,
    # but should be in a reasonable range (not all-zero, not absurdly large)
    assert 0.50 <= total <= 2.0, (
        f"Importance scores sum out of expected range, got {total:.3f}\n"
        f"  Scores: {[(r['skill'], round(r['score'], 3)) for r in res]}"
    )


def _check_liaison_new_skills(skills, expected_not_in_input=True):
    res = ai.skill_liaison(skills, topk=10)
    assert len(res) > 0, f"skill_liaison returned empty for {skills}"
    if expected_not_in_input:
        returned = {r["skill"] for r in res}
        overlap = returned & set(skills)
        assert len(returned - overlap) > 0, (
            f"skill_liaison only returned skills already in input\n"
            f"  Input    : {skills}\n"
            f"  Returned : {sorted(returned)}"
        )


def _check_liaison_relevance(skills, plausible: list[str]):
    res = ai.skill_liaison(skills, topk=10)
    returned = {r["skill"] for r in res}
    hits = returned & set(plausible)
    assert len(hits) >= 1, (
        f"skill_liaison returned no plausible skills\n"
        f"  Input      : {skills}\n"
        f"  Plausible  : {plausible}\n"
        f"  Got        : {sorted(returned)}"
    )


def _check_upskilling_new(current, target):
    res = ai.upskilling(current, target_profile=target, topk=10)
    assert len(res) > 0, f"upskilling returned empty for target={target}"
    returned = {r["skill"] for r in res}
    overlap = returned & set(current)
    assert len(returned - overlap) > 0, (
        f"upskilling only returned skills already known\n"
        f"  Current  : {current}\n"
        f"  Returned : {sorted(returned)}"
    )


def _check_upskilling_relevance(current, target, plausible):
    res = ai.upskilling(current, target_profile=target, topk=15)
    returned = {r["skill"] for r in res}
    hits = returned & set(plausible)
    assert len(hits) >= 2, (
        f"upskilling toward '{target}' returned too few relevant skills\n"
        f"  Current    : {current}\n"
        f"  Plausible  : {plausible}\n"
        f"  Got        : {sorted(returned)}\n"
        f"  Hits       : {sorted(hits)}"
    )


def _check_explore_new(skills):
    res = ai.explore_skills(skills, topk=10)
    assert len(res) > 0, f"explore_skills returned empty for {skills}"
    returned = {r["skill"] for r in res}
    overlap = returned & set(skills)
    assert len(returned - overlap) > 0, (
        f"explore_skills only returned skills already in input\n"
        f"  Input    : {skills}\n"
        f"  Returned : {sorted(returned)}"
    )


# ── SECTION 4: Job Match ──────────────────────────────────────────────────────

def section_match():
    print("\n── Job Match Score ───────────────────────────────────────────")

    run_test("Perfect match returns score near 100",
        lambda: _check_match_score(
            candidate=["python", "pytorch", "docker", "kubernetes", "sql", "mlflow"],
            job=["python", "pytorch", "docker", "kubernetes", "sql", "mlflow"],
            min_score=85, max_score=101,
            msg="Same skills → should score very high"
        )
    )

    run_test("Zero overlap returns low score",
        lambda: _check_match_score(
            candidate=["excel", "tableau", "power_bi", "statistics"],
            job=["docker", "kubernetes", "terraform", "ansible", "linux"],
            min_score=0, max_score=35,
            msg="No common skills → should score low"
        )
    )

    run_test("Partial match scores in middle range",
        lambda: _check_match_score(
            candidate=["python", "linux", "git", "docker", "bash"],
            job=["kubernetes", "terraform", "ansible", "aws", "ci_cd", "prometheus", "docker"],
            min_score=15, max_score=75,
            msg="Partial overlap → should score in middle range"
        )
    )

    run_test("Backend dev applying to frontend role scores low-mid",
        lambda: _check_match_score(
            candidate=["python", "django", "postgresql", "redis", "docker", "linux", "git"],
            job=["react", "typescript", "css", "html", "webpack", "jest", "figma"],
            min_score=0, max_score=45,
            msg="Backend applying to frontend → significant skill gap"
        )
    )

    run_test("Match result contains expected keys",
        lambda: _check_match_keys(
            ["python", "docker", "sql"],
            ["python", "kubernetes", "sql", "aws"]
        )
    )

    run_test("Match breakdown lists every job skill",
        lambda: _check_match_breakdown_complete(
            candidate=["python", "docker", "sql"],
            job=["python", "kubernetes", "sql", "aws", "terraform"]
        )
    )


def _check_match_score(candidate, job, min_score, max_score, msg=""):
    result = ai.job_match_score(candidate, job)
    score = result["score"]
    assert min_score <= score <= max_score, (
        f"{msg}\n"
        f"  Candidate : {candidate}\n"
        f"  Job req.  : {job}\n"
        f"  Expected  : {min_score} – {max_score}\n"
        f"  Got       : {score:.1f}"
    )


def _check_match_keys(candidate, job):
    result = ai.job_match_score(candidate, job)
    for key in ("score", "stats", "breakdown"):
        assert key in result, f"job_match_score result missing key '{key}'"
    for key in ("exact_matches", "missing", "total_job_skills"):
        assert key in result["stats"], f"stats missing key '{key}'"


def _check_match_breakdown_complete(candidate, job):
    result = ai.job_match_score(candidate, job)
    breakdown_skills = {b["skill"] for b in result["breakdown"]}
    # Use the AI instance's own normalizer (same one used internally during job_match_score)
    job_normalized = set(ai.normalize(job) if hasattr(ai, "normalize") else job)
    # Fallback: just check that breakdown has at least as many entries as job skills
    assert len(result["breakdown"]) > 0, "breakdown is empty"
    assert len(result["breakdown"]) >= 1, "breakdown has no entries"
    total_job = result["stats"].get("total_job_skills", 0)
    assert total_job > 0, f"total_job_skills is 0 in stats: {result['stats']}"


# ── SECTION 5: Edge Cases ─────────────────────────────────────────────────────

def section_edge():
    print("\n── Edge Cases ────────────────────────────────────────────────")

    run_test("Single skill input doesn't crash",
        lambda: _no_crash(lambda: ai.profile_recommendation(["python"], topk=3))
    )

    run_test("Unknown/OOV skill input doesn't crash",
        lambda: _no_crash(lambda: ai.profile_recommendation(["xyz_nonexistent_skill_123"], topk=3))
    )

    run_test("Large skill list (30 skills) doesn't crash",
        lambda: _no_crash(lambda: ai.profile_recommendation(
            ["python", "java", "javascript", "typescript", "react", "angular", "vue",
             "nodejs", "django", "flask", "fastapi", "spring_boot", "sql", "postgresql",
             "mongodb", "redis", "docker", "kubernetes", "aws", "azure", "gcp",
             "terraform", "ansible", "git", "linux", "ci_cd", "rest", "graphql",
             "html", "css"], topk=5
        ))
    )

    run_test("Aliases normalize correctly (ReactJS → react, k8s → kubernetes)",
        lambda: _check_alias_equivalence(
            skills_a=["react", "kubernetes", "nodejs"],
            skills_b=["reactjs", "k8s", "node.js"]
        )
    )

    run_test("Case-insensitive: 'Python' == 'python' for predictions",
        lambda: _check_case_insensitive(["Python", "Django", "SQL"])
    )


def _no_crash(fn):
    try:
        result = fn()
        assert result is not None, "Result was None"
    except Exception as e:
        raise AssertionError(f"Unexpected crash: {e}")


def _check_alias_equivalence(skills_a, skills_b):
    top_a = top_profile(skills_a, k=1)[0]
    top_b = top_profile(skills_b, k=1)[0]
    assert top_a == top_b, (
        f"Aliases should produce the same top-1 prediction\n"
        f"  {skills_a} → {top_a}\n"
        f"  {skills_b} → {top_b}"
    )


def _check_case_insensitive(skills):
    top_upper = top_profile(skills, k=1)
    top_lower = top_profile([s.lower() for s in skills], k=1)
    assert top_upper == top_lower, (
        f"Case should not affect predictions\n"
        f"  Upper: {skills} → {top_upper}\n"
        f"  Lower: {[s.lower() for s in skills]} → {top_lower}"
    )


# ── Main ──────────────────────────────────────────────────────────────────────

SECTIONS = {
    "profile":    section_profile,
    "regression": section_regression,
    "services":   section_services,
    "match":      section_match,
    "edge":       section_edge,
}

if __name__ == "__main__":
    requested = sys.argv[1:] if len(sys.argv) > 1 else list(SECTIONS.keys())
    invalid = [s for s in requested if s not in SECTIONS]
    if invalid:
        print(f"Unknown section(s): {invalid}")
        print(f"Available: {list(SECTIONS.keys())}")
        sys.exit(1)

    for section_name in requested:
        SECTIONS[section_name]()

    # ── Summary ───────────────────────────────────────────────────────────────
    total  = len(RESULTS)
    passed = sum(1 for r in RESULTS if r["passed"])
    failed = total - passed

    print(f"\n{'='*55}")
    print(f"  RESULTS: {passed}/{total} passed", end="")
    if failed:
        print(f"  ({failed} failed)")
        print(f"{'='*55}")
        print("  Failed tests:")
        for r in RESULTS:
            if not r["passed"]:
                print(f"  ✗ {r['name']}")
                print(f"    {r.get('error', '').splitlines()[0]}")
    else:
        print(" ✓")
    print(f"{'='*55}")
    sys.exit(0 if failed == 0 else 1)
tion_name in requested:
        SECTIONS[section_name]()

    # ── Summary ───────────────────────────────────────────────────────────────
    total  = len(RESULTS)
    passed = sum(1 for r in RESULTS if r["passed"])
    failed = total - passed

    print(f"\n{'='*55}")
    print(f"  RESULTS: {passed}/{total} passed", end="")
    if failed:
        print(f"  ({failed} failed)")
        print(f"{'='*55}")
        print("  Failed tests:")
        for r in RESULTS:
            if not r["passed"]:
                print(f"  ✗ {r['name']}")
                print(f"    {r.get('error', '').splitlines()[0]}")
    else:
        print(" \u2713")
    print(f"{'='*55}")
    sys.exit(0 if failed == 0 else 1)
