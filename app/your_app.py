from __future__ import annotations

import json
import re
import sys
import tempfile
from functools import lru_cache
from pathlib import Path
from pydantic import BaseModel

try:
    from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
    from fastapi.responses import HTMLResponse, JSONResponse
except ModuleNotFoundError as exc:
    raise RuntimeError(
        "Missing runtime dependencies for the example app. "
        "Install: fastapi uvicorn python-multipart pymupdf"
    ) from exc


PROJECT_ROOT = Path(__file__).resolve().parent
PARENT_DIR = PROJECT_ROOT.parent

if str(PARENT_DIR) not in sys.path:
    sys.path.insert(0, str(PARENT_DIR))

from cv_parser import parse_cv
from models.config import ModelConfig
from models.inference import JobMarketAI


APP_TITLE = "CV Skill Explorer"
OLLAMA_MODEL = "qwen2.5:14b"
OLLAMA_BASE_URL = "http://127.0.0.1:11434"

app = FastAPI(title=APP_TITLE)


HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>CV Skill Explorer</title>
  <style>
    :root {
      --bg: #f3efe7;
      --ink: #1d2a32;
      --muted: #54636b;
      --panel: rgba(255, 252, 246, 0.92);
      --line: rgba(29, 42, 50, 0.12);
      --accent: #0e7a68;
      --accent-soft: rgba(14, 122, 104, 0.12);
      --accent-2: #d96c3f;
      --shadow: 0 18px 50px rgba(29, 42, 50, 0.12);
      --radius: 22px;
    }

    * { box-sizing: border-box; }

    body {
      margin: 0;
      color: var(--ink);
      font-family: "Segoe UI Variable Display", "Aptos", "Trebuchet MS", sans-serif;
      background:
        radial-gradient(circle at top left, rgba(217, 108, 63, 0.18), transparent 32%),
        radial-gradient(circle at top right, rgba(14, 122, 104, 0.15), transparent 28%),
        linear-gradient(180deg, #fbf8f1 0%, var(--bg) 100%);
      min-height: 100vh;
    }

    .shell {
      max-width: 1220px;
      margin: 0 auto;
      padding: 32px 20px 48px;
    }

    .hero {
      display: grid;
      grid-template-columns: 1.2fr 0.8fr;
      gap: 18px;
      margin-bottom: 22px;
    }

    .hero-card, .panel {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: var(--radius);
      box-shadow: var(--shadow);
      backdrop-filter: blur(10px);
    }

    .hero-card {
      padding: 28px;
      overflow: hidden;
      position: relative;
    }

    .hero-card::after {
      content: "";
      position: absolute;
      inset: auto -40px -50px auto;
      width: 180px;
      height: 180px;
      border-radius: 999px;
      background: radial-gradient(circle, rgba(14, 122, 104, 0.18), transparent 70%);
    }

    h1 {
      margin: 0 0 10px;
      font-size: clamp(2rem, 4vw, 3.2rem);
      line-height: 0.95;
      letter-spacing: -0.03em;
    }

    .lead {
      margin: 0;
      font-size: 1.02rem;
      line-height: 1.6;
      color: var(--muted);
      max-width: 58ch;
    }

    .meta {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      margin-top: 18px;
    }

    .pill {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 10px 14px;
      border-radius: 999px;
      border: 1px solid var(--line);
      background: rgba(255, 255, 255, 0.56);
      font-size: 0.92rem;
    }

    .panel {
      padding: 22px;
    }

    .uploader {
      display: grid;
      gap: 14px;
    }

    .dropzone {
      border: 2px dashed rgba(14, 122, 104, 0.35);
      border-radius: 18px;
      background: linear-gradient(135deg, rgba(14, 122, 104, 0.06), rgba(217, 108, 63, 0.08));
      padding: 28px 20px;
      text-align: center;
      transition: transform .18s ease, border-color .18s ease, background .18s ease;
      cursor: pointer;
    }

    .dropzone.dragover {
      transform: translateY(-2px);
      border-color: var(--accent);
      background: linear-gradient(135deg, rgba(14, 122, 104, 0.14), rgba(217, 108, 63, 0.14));
    }

    .dropzone strong {
      display: block;
      font-size: 1.05rem;
      margin-bottom: 8px;
    }

    .hint, .status {
      color: var(--muted);
      font-size: 0.92rem;
    }

    .controls {
      display: grid;
      gap: 12px;
    }

    input[type="text"] {
      width: 100%;
      padding: 13px 14px;
      border-radius: 14px;
      border: 1px solid var(--line);
      background: rgba(255, 255, 255, 0.82);
      color: var(--ink);
      font-size: 0.95rem;
    }

    button {
      border: none;
      border-radius: 16px;
      padding: 14px 18px;
      font-size: 0.96rem;
      font-weight: 700;
      color: white;
      background: linear-gradient(135deg, var(--accent), #145b83);
      cursor: pointer;
      transition: transform .18s ease, box-shadow .18s ease;
      box-shadow: 0 14px 24px rgba(14, 122, 104, 0.22);
    }

    button:hover { transform: translateY(-1px); }
    button:disabled { opacity: 0.6; cursor: wait; transform: none; }

    .results {
      display: grid;
      grid-template-columns: repeat(12, 1fr);
      gap: 18px;
      margin-top: 20px;
    }

    .full { grid-column: span 12; }
    .half { grid-column: span 6; }
    .third { grid-column: span 4; }

    .section-title {
      margin: 0 0 14px;
      font-size: 1.08rem;
      letter-spacing: -0.02em;
    }

    .chips {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
    }

    .chip {
      padding: 8px 12px;
      border-radius: 999px;
      background: var(--accent-soft);
      color: var(--ink);
      font-size: 0.9rem;
      border: 1px solid rgba(14, 122, 104, 0.14);
    }

    .metric-grid {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 12px;
    }

    .metric {
      padding: 16px;
      border-radius: 18px;
      background: rgba(255, 255, 255, 0.7);
      border: 1px solid var(--line);
    }

    .metric-label {
      display: block;
      font-size: 0.85rem;
      color: var(--muted);
      margin-bottom: 4px;
    }

    .metric strong {
      font-size: 1.35rem;
    }

    .list {
      display: grid;
      gap: 10px;
      margin: 0;
      padding: 0;
      list-style: none;
    }

    .list-item {
      padding: 13px 14px;
      border-radius: 16px;
      border: 1px solid var(--line);
      background: rgba(255, 255, 255, 0.7);
      display: flex;
      justify-content: space-between;
      gap: 12px;
      align-items: center;
    }

    .score {
      color: var(--accent);
      font-weight: 700;
      white-space: nowrap;
    }

    pre {
      margin: 0;
      padding: 16px;
      border-radius: 18px;
      background: #162129;
      color: #e8f0ec;
      overflow: auto;
      font-size: 0.84rem;
      line-height: 1.5;
    }

    .empty {
      color: var(--muted);
      font-style: italic;
    }

    .error {
      background: rgba(217, 108, 63, 0.12);
      border: 1px solid rgba(217, 108, 63, 0.28);
      color: #8d3c1c;
      padding: 14px 16px;
      border-radius: 16px;
    }

    @media (max-width: 980px) {
      .hero, .metric-grid { grid-template-columns: 1fr; }
      .half, .third { grid-column: span 12; }
    }

    /* ── Job Match Scorer ──────────────────────────────────────────────── */
    .match-section { margin-bottom: 22px; }

    .match-inputs {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 16px;
      margin-bottom: 16px;
    }

    .match-inputs label {
      display: block;
      font-size: 0.88rem;
      color: var(--muted);
      margin-bottom: 6px;
    }

    .match-inputs textarea {
      width: 100%;
      min-height: 88px;
      padding: 12px 14px;
      border-radius: 14px;
      border: 1px solid var(--line);
      background: rgba(255, 255, 255, 0.82);
      color: var(--ink);
      font-size: 0.92rem;
      font-family: inherit;
      resize: vertical;
    }

    .match-row {
      display: flex;
      align-items: center;
      gap: 14px;
      flex-wrap: wrap;
    }

    #matchStatus { font-size: 0.9rem; color: var(--muted); }

    .score-row {
      display: flex;
      align-items: flex-start;
      gap: 28px;
      margin: 22px 0 18px;
      flex-wrap: wrap;
    }

    .score-circle {
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      width: 130px;
      height: 130px;
      border-radius: 999px;
      border: 6px solid var(--accent);
      background: var(--accent-soft);
      flex-shrink: 0;
      transition: border-color .3s, background .3s;
    }

    .score-circle.score-mid  { border-color: #c97d2a; background: rgba(201,125,42,.10); }
    .score-circle.score-low  { border-color: var(--accent-2); background: rgba(217,108,63,.10); }

    .score-num {
      font-size: 2.5rem;
      font-weight: 800;
      line-height: 1;
      letter-spacing: -0.04em;
      color: var(--accent);
    }

    .score-circle.score-mid .score-num { color: #c97d2a; }
    .score-circle.score-low .score-num { color: var(--accent-2); }
    .score-circle small { font-size: 0.82rem; color: var(--muted); }

    .match-stat-grid {
      display: grid;
      grid-template-columns: repeat(2, 1fr);
      gap: 10px;
      flex: 1;
      min-width: 200px;
    }

    .match-stat {
      padding: 14px;
      border-radius: 16px;
      background: rgba(255,255,255,.7);
      border: 1px solid var(--line);
    }

    .match-stat .stat-label {
      display: block;
      font-size: 0.82rem;
      color: var(--muted);
      margin-bottom: 4px;
    }

    .match-stat strong { font-size: 1.25rem; }

    .breakdown-list {
      display: grid;
      gap: 8px;
      margin: 0;
      padding: 0;
      list-style: none;
    }

    .bd-item {
      padding: 12px 14px;
      border-radius: 16px;
      border: 1px solid var(--line);
      background: rgba(255,255,255,.7);
      display: grid;
      grid-template-columns: 1fr auto auto auto;
      gap: 12px;
      align-items: center;
    }

    .bd-skill  { font-weight: 600; font-size: 0.95rem; }
    .bd-hint   { font-size: 0.82rem; color: var(--muted); margin-top: 2px; }

    .status-badge {
      display: inline-block;
      padding: 4px 10px;
      border-radius: 999px;
      font-size: 0.8rem;
      font-weight: 700;
      white-space: nowrap;
    }

    .status-matched { background: rgba(14,122,104,.14);  color: var(--accent);  }
    .status-similar { background: rgba(201,125,42,.14);  color: #9a6020;        }
    .status-missing   { background: rgba(217,108,63,.14);  color: #8d3c1c;        }
    .status-learnable { background: rgba(160,100,200,.14);  color: #6b2fa0;        }

    .imp-bar-wrap {
      width: 72px;
      height: 6px;
      background: var(--line);
      border-radius: 999px;
      overflow: hidden;
    }

    .imp-bar {
      height: 100%;
      border-radius: 999px;
      background: var(--accent);
      transition: width .35s ease;
    }

    @media (max-width: 700px) {
      .match-inputs          { grid-template-columns: 1fr; }
      .bd-item               { grid-template-columns: 1fr auto; }
      .imp-bar-wrap          { display: none; }
    }
  </style>
</head>
<body>
  <main class="shell">
    <section class="hero">
      <article class="hero-card">
        <h1>Drop a CV, parse it with Qwen, then explore every model service.</h1>
        <p class="lead">
          This playground extracts structured CV data through your local Ollama runtime,
          pulls the candidate skills out of the parsed JSON, and runs profile recommendation,
          skill importance, skill liaison, upskilling, and open exploration in one place.
        </p>
        <div class="meta">
          <span class="pill">Ollama model: <strong>qwen2.5:14b</strong></span>
          <span class="pill">Inference assets: <strong>weights_tech</strong></span>
          <span class="pill">Workflow: <strong>PDF → parser → skills → model</strong></span>
        </div>
      </article>

      <section class="panel uploader">
        <div style="display: flex; gap: 10px; margin-bottom: 20px;">
          <button id="tabPdfBtn" type="button" style="flex: 1; padding: 10px;">Upload PDF CV</button>
          <button id="tabManualBtn" type="button" style="flex: 1; padding: 10px; background: var(--muted);">Manual Skills</button>
        </div>

        <div id="pdfUploadSection">
          <div id="dropzone" class="dropzone">
            <strong>Drag & drop a PDF CV here</strong>
            <span class="hint">or click to choose a file</span>
            <input id="fileInput" type="file" accept=".pdf,application/pdf" hidden />
          </div>
        </div>

        <div id="manualInputSection" style="display: none;">
          <label for="manualSkillsInput"><span class="hint">Enter candidate skills (comma-separated)</span></label>
          <textarea id="manualSkillsInput" placeholder="python, sql, pytorch, docker, linux…" style="width: 100%; min-height: 100px; padding: 12px 14px; border-radius: 14px; border: 1px solid var(--line); background: rgba(255, 255, 255, 0.82); resize: vertical; margin-top: 8px; font-family: inherit; font-size: 0.92rem;"></textarea>
        </div>

        <div class="controls" style="margin-top: 14px;">
          <label>
            <div class="hint">Optional target profile for upskilling</div>
            <input id="targetProfile" type="text" placeholder="e.g. ml_engineer, data_engineer, cloud_architect" />
          </label>
          <button id="analyzeBtn" type="button">Analyze</button>
          <div id="status" class="status">Waiting for input.</div>
        </div>
      </section>
    </section>

    <!-- ── Job Match Scorer ──────────────────────────────────────────── -->
    <section class="panel match-section">
      <h2 class="section-title">Job Match Scorer</h2>
      <p class="lead" style="margin-bottom:16px;">
        Enter the candidate's skills and the job's required skills to get a
        weighted match score — powered by the model's attention-based importance
        weights and embedding-space similarity.
      </p>

      <div class="match-inputs">
        <div>
          <label for="candidateSkills">Candidate Skills <span class="hint">(comma-separated)</span></label>
          <textarea id="candidateSkills" placeholder="python, sql, pytorch, docker, linux…"></textarea>
        </div>
        <div>
          <label for="jobSkills">Job Required Skills <span class="hint">(comma-separated)</span></label>
          <textarea id="jobSkills" placeholder="python, react, kubernetes, ci_cd, aws…"></textarea>
        </div>
      </div>

      <div class="match-row">
        <button id="matchBtn" type="button">Calculate Match</button>
        <span id="matchStatus"></span>
      </div>

      <div id="matchResults" style="display:none; margin-top:20px;">
        <div class="score-row">
          <div id="scoreCircle" class="score-circle">
            <span id="scoreNum" class="score-num">0</span>
            <small>/ 100</small>
          </div>
          <div id="matchStatGrid" class="match-stat-grid"></div>
        </div>
        <ul id="matchBreakdown" class="breakdown-list"></ul>
      </div>
    </section>

    <div id="errorBox" class="error" style="display:none;"></div>

    <section id="results" class="results" style="display:none;">
      <article class="panel full">
        <h2 class="section-title">Candidate Snapshot</h2>
        <div id="metrics" class="metric-grid"></div>
      </article>

      <article class="panel full">
        <h2 class="section-title">Extracted Skills</h2>
        <div id="skills" class="chips"></div>
      </article>

      <article class="panel half">
        <h2 class="section-title">Profile Recommendation</h2>
        <ul id="profiles" class="list"></ul>
      </article>

      <article class="panel half">
        <h2 class="section-title">Upskilling</h2>
        <div class="hint" id="upskillTarget"></div>
        <ul id="upskilling" class="list" style="margin-top:10px;"></ul>
      </article>

      <article class="panel third">
        <h2 class="section-title">Skill Importance</h2>
        <ul id="importance" class="list"></ul>
      </article>

      <article class="panel third">
        <h2 class="section-title">Skill Liaison</h2>
        <ul id="liaison" class="list"></ul>
      </article>

      <article class="panel third">
        <h2 class="section-title">Explore Skills</h2>
        <ul id="explore" class="list"></ul>
      </article>

      <article class="panel full">
        <h2 class="section-title">Parsed CV JSON</h2>
        <pre id="parsedJson"></pre>
      </article>
    </section>
  </main>

  <script>
    const dropzone = document.getElementById("dropzone");
    const fileInput = document.getElementById("fileInput");
    const analyzeBtn = document.getElementById("analyzeBtn");
    const targetProfileInput = document.getElementById("targetProfile");
    const statusBox = document.getElementById("status");
    const errorBox = document.getElementById("errorBox");
    const results = document.getElementById("results");

    let selectedFile = null;

    const pdfUploadSection = document.getElementById("pdfUploadSection");
    const manualInputSection = document.getElementById("manualInputSection");
    const tabPdfBtn = document.getElementById("tabPdfBtn");
    const tabManualBtn = document.getElementById("tabManualBtn");
    const manualSkillsInput = document.getElementById("manualSkillsInput");

    let isManualMode = false;

    tabPdfBtn.addEventListener("click", () => {
      isManualMode = false;
      tabPdfBtn.style.background = "linear-gradient(135deg, var(--accent), #145b83)";
      tabManualBtn.style.background = "var(--muted)";
      pdfUploadSection.style.display = "block";
      manualInputSection.style.display = "none";
      setStatus(selectedFile ? `Selected: ${selectedFile.name}` : "Waiting for a PDF.");
    });

    tabManualBtn.addEventListener("click", () => {
      isManualMode = true;
      tabManualBtn.style.background = "linear-gradient(135deg, var(--accent), #145b83)";
      tabPdfBtn.style.background = "var(--muted)";
      pdfUploadSection.style.display = "none";
      manualInputSection.style.display = "block";
      setStatus("Waiting for manual skills input.");
    });

    const setStatus = (message) => { statusBox.textContent = message; };

    const showError = (message) => {
      errorBox.style.display = "block";
      errorBox.textContent = message;
    };

    const clearError = () => {
      errorBox.style.display = "none";
      errorBox.textContent = "";
    };

    const setSelectedFile = (file) => {
      selectedFile = file;
      if (file) {
        setStatus(`Selected: ${file.name}`);
      } else {
        setStatus("Waiting for a PDF.");
      }
    };

    ["dragenter", "dragover"].forEach((eventName) => {
      dropzone.addEventListener(eventName, (event) => {
        event.preventDefault();
        dropzone.classList.add("dragover");
      });
    });

    ["dragleave", "drop"].forEach((eventName) => {
      dropzone.addEventListener(eventName, (event) => {
        event.preventDefault();
        dropzone.classList.remove("dragover");
      });
    });

    dropzone.addEventListener("click", () => fileInput.click());
    fileInput.addEventListener("change", () => setSelectedFile(fileInput.files[0]));
    dropzone.addEventListener("drop", (event) => {
      const file = event.dataTransfer.files[0];
      setSelectedFile(file);
    });

    const renderList = (elementId, items, labelKey, scoreKey, formatter = null) => {
      const element = document.getElementById(elementId);
      if (!items || !items.length) {
        element.innerHTML = '<li class="empty">No data returned.</li>';
        return;
      }
      element.innerHTML = items.map((item) => {
        const label = item[labelKey];
        const score = formatter ? formatter(item) : item[scoreKey];
        return `
          <li class="list-item">
            <span>${label}</span>
            <span class="score">${score}</span>
          </li>
        `;
      }).join("");
    };

    const renderMetrics = (data) => {
      const metrics = document.getElementById("metrics");
      const parsed = data.parsed_cv || {};
      const summary = data.summary || {};
      metrics.innerHTML = `
        <div class="metric">
          <span class="metric-label">Title</span>
          <strong>${parsed.title || "Unknown"}</strong>
        </div>
        <div class="metric">
          <span class="metric-label">Skills</span>
          <strong>${summary.skill_count ?? 0}</strong>
        </div>
        <div class="metric">
          <span class="metric-label">Experiences</span>
          <strong>${summary.experience_count ?? 0}</strong>
        </div>
        <div class="metric">
          <span class="metric-label">Target Used</span>
          <strong>${data.target_profile_used || "None"}</strong>
        </div>
      `;
    };

    const renderSkills = (skills) => {
      const element = document.getElementById("skills");
      if (!skills || !skills.length) {
        element.innerHTML = '<span class="empty">No skills were extracted.</span>';
        return;
      }
      element.innerHTML = skills.map((skill) => `<span class="chip">${skill}</span>`).join("");
    };

    const renderResult = (data) => {
      renderMetrics(data);
      renderSkills(data.analysis.normalized_skills || data.extracted_skill_names || []);
      renderList("profiles", data.analysis.profile_recommendation, "profile", "confidence", (item) => `${(item.confidence * 100).toFixed(1)}%`);
      renderList("importance", data.analysis.skill_importance, "skill", "score", (item) => item.score.toFixed(4));
      renderList("liaison", data.analysis.skill_liaison, "skill", "score", (item) => item.score.toFixed(4));
      renderList("explore", data.analysis.explore_skills, "skill", "score", (item) => item.score.toFixed(4));
      renderList("upskilling", data.analysis.upskilling, "skill", "score", (item) => item.score.toFixed(4));

      document.getElementById("upskillTarget").textContent =
        `Using target profile: ${data.target_profile_used || "none"}`;
      document.getElementById("parsedJson").textContent =
        JSON.stringify(data.parsed_cv, null, 2);

      results.style.display = "grid";
    };

    analyzeBtn.addEventListener("click", async () => {
      clearError();
      results.style.display = "none";

      analyzeBtn.disabled = true;

      try {
        if (isManualMode) {
          const rawSkills = manualSkillsInput.value;
          const candidateSkills = rawSkills.split(/[,\\n]+/).map(s => s.trim()).filter(Boolean);
          if (!candidateSkills.length) {
            throw new Error("Please enter at least one candidate skill.");
          }
          
          setStatus("Analyzing manual skills...");
          
          const response = await fetch("/api/analyze_manual", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              skills: candidateSkills,
              target_profile: targetProfileInput.value || ""
            }),
          });
          
          const payload = await response.json();
          if (!response.ok) {
            throw new Error(payload.detail || "Analysis failed.");
          }
          renderResult(payload);
          setStatus("Analysis complete.");
          
        } else {
          if (!selectedFile) {
            throw new Error("Choose a PDF CV first.");
          }
          setStatus("Uploading PDF and analyzing with Ollama...");

          const formData = new FormData();
          formData.append("file", selectedFile);
          formData.append("target_profile", targetProfileInput.value || "");

          const response = await fetch("/api/analyze", {
            method: "POST",
            body: formData,
          });

          const payload = await response.json();
          if (!response.ok) {
            throw new Error(payload.detail || "Analysis failed.");
          }

          renderResult(payload);
          setStatus("Analysis complete.");
        }
      } catch (error) {
        showError(error.message);
        setStatus("Analysis failed.");
      } finally {
        analyzeBtn.disabled = false;
      }
    });

    // ── Job Match Scorer ─────────────────────────────────────────────────
    const matchBtn       = document.getElementById("matchBtn");
    const matchStatus    = document.getElementById("matchStatus");
    const matchResults   = document.getElementById("matchResults");
    const scoreCircle    = document.getElementById("scoreCircle");
    const scoreNumEl     = document.getElementById("scoreNum");
    const matchStatGrid  = document.getElementById("matchStatGrid");
    const matchBreakdown = document.getElementById("matchBreakdown");

    const parseSkillInput = (text) =>
      text.split(/[,\\n]+/).map(s => s.trim()).filter(Boolean);

    const renderMatchResult = (data) => {
      const score = data.score;

      scoreNumEl.textContent = score.toFixed(1);
      scoreCircle.className = "score-circle" +
        (score >= 70 ? "" : score >= 45 ? " score-mid" : " score-low");

      const s = data.stats;
      matchStatGrid.innerHTML = `
        <div class="match-stat">
          <span class="stat-label">Exact Matches</span>
          <strong style="color:var(--accent)">${s.exact_matches}</strong>
        </div>
        <div class="match-stat">
          <span class="stat-label">Similar Skills</span>
          <strong style="color:#c97d2a">${s.similar_matches}</strong>
        </div>
        <div class="match-stat">
          <span class="stat-label">Learnable Skills</span>
          <strong style="color:#6b2fa0">${s.learnable_matches ?? 0}</strong>
        </div>
        <div class="match-stat">
          <span class="stat-label">Missing Skills</span>
          <strong style="color:var(--accent-2)">${s.missing}</strong>
        </div>
        <div class="match-stat">
          <span class="stat-label">Job Skills Total</span>
          <strong>${s.total_job_skills}</strong>
        </div>
      `;

      const maxImp = Math.max(...data.breakdown.map(b => b.importance), 1e-9);

      matchBreakdown.innerHTML = data.breakdown.map(b => {
        const badgeClass = `status-badge status-${b.status}`;
        const badgeLabel = b.status === "matched"   ? "Matched"
                         : b.status === "similar"    ? "Similar"
                         : b.status === "learnable"  ? "Learnable"
                         :                             "Missing";

        let hint = "";
        if (b.status === "similar" && b.best_match) {
          hint = `Similar to <strong>${b.best_match}</strong> &nbsp;(${(b.similarity * 100).toFixed(0)}% cosine match)`;
        } else if (b.status === "learnable" && b.best_match) {
          hint = `Learnable via <strong>${b.best_match}</strong> &nbsp;(${(b.similarity * 100).toFixed(0)}% proximity)`;
        } else if (b.status === "missing" && b.best_match && b.similarity !== null) {
          hint = `Closest: <strong>${b.best_match}</strong> &nbsp;(${(b.similarity * 100).toFixed(0)}%)`;
        }

        const barPct = (b.importance / maxImp * 100).toFixed(1);

        return `
          <li class="bd-item">
            <div>
              <div class="bd-skill">${b.skill}</div>
              ${hint ? `<div class="bd-hint">${hint}</div>` : ""}
            </div>
            <span class="${badgeClass}">${badgeLabel}</span>
            <div class="imp-bar-wrap" title="Importance: ${b.importance_pct}% of total">
              <div class="imp-bar" style="width:${barPct}%"></div>
            </div>
            <span class="score" title="Importance: ${b.importance_pct}%">${b.importance_pct}%</span>
          </li>
        `;
      }).join("");

      matchResults.style.display = "block";
    };

    matchBtn.addEventListener("click", async () => {
      const candidateSkills = parseSkillInput(
        document.getElementById("candidateSkills").value
      );
      const jobSkills = parseSkillInput(
        document.getElementById("jobSkills").value
      );

      if (!candidateSkills.length || !jobSkills.length) {
        matchStatus.textContent = "Please enter skills for both the candidate and the job.";
        return;
      }

      matchBtn.disabled = true;
      matchStatus.textContent = "Calculating match...";
      matchResults.style.display = "none";

      try {
        const response = await fetch("/api/job_match", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            candidate_skills: candidateSkills,
            job_skills: jobSkills,
          }),
        });

        const payload = await response.json();
        if (!response.ok) {
          throw new Error(payload.detail || "Match calculation failed.");
        }

        renderMatchResult(payload);
        matchStatus.textContent = "Done.";
      } catch (err) {
        matchStatus.textContent = `Error: ${err.message}`;
      } finally {
        matchBtn.disabled = false;
      }
    });
  </script>
</body>
</html>

"""

def slugify_profile(value: str) -> str:
    text = re.sub(r"[^a-z0-9]+", "_", (value or "").strip().lower())
    return re.sub(r"_+", "_", text).strip("_")


def unique_skill_names(parsed_cv: dict) -> list[str]:
    seen = set()
    names: list[str] = []
    for item in parsed_cv.get("skills", []):
        name = str(item.get("name", "")).strip()
        if not name:
            continue
        key = name.lower()
        if key in seen:
            continue
        seen.add(key)
        names.append(name)
    return names


@lru_cache(maxsize=1)
def get_job_market_ai() -> JobMarketAI:
    cfg = ModelConfig()
    return JobMarketAI(cfg=cfg, device="auto")


def build_analysis(skills: list[str], requested_target_profile: str) -> tuple[dict, str]:
    ai = get_job_market_ai()

    recommendations = ai.profile_recommendation(skills, topk=5)
    resolved_target = slugify_profile(requested_target_profile)
    if not resolved_target or resolved_target not in ai.profile_vocab:
        resolved_target = recommendations[0]["profile"] if recommendations else ""

    analysis = {
        "normalized_skills": ai._normalize_input(skills),
        "profile_recommendation": recommendations,
        "skill_importance": ai.skill_importance(skills),
        "skill_liaison": ai.skill_liaison(skills, topk=10),
        "explore_skills": ai.explore_skills(skills, topk=10),
        "upskilling": ai.upskilling(skills, target_profile=resolved_target, topk=10) if resolved_target else [],
    }
    return analysis, resolved_target


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    return HTML


@app.get("/api/health")
def health() -> JSONResponse:
    ai = get_job_market_ai()
    return JSONResponse(
        {
            "status": "ok",
            "ollama_model": OLLAMA_MODEL,
            "ollama_base_url": OLLAMA_BASE_URL,
            "profiles": len(ai.profile_vocab),
            "skills": len(ai.skill_vocab) - 1,
            "assets_dir": str(ModelConfig().model_dir),
        }
    )


@app.post("/api/analyze")
async def analyze_cv(
    file: UploadFile = File(...),
    target_profile: str = Form(default=""),
) -> JSONResponse:
    filename = file.filename or "uploaded_cv.pdf"
    suffix = Path(filename).suffix.lower()
    if suffix != ".pdf":
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    temp_path: Path | None = None
    try:
        payload = await file.read()
        if not payload:
            raise HTTPException(status_code=400, detail="The uploaded PDF is empty.")

        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(payload)
            temp_path = Path(tmp.name)

        parsed_cv = parse_cv(
            str(temp_path),
            use_api=False,
            model_name=OLLAMA_MODEL,
            provider="ollama",
            ollama_base_url=OLLAMA_BASE_URL,
        )

        skill_names = unique_skill_names(parsed_cv)
        if len(skill_names) < 1:
            raise HTTPException(
                status_code=422,
                detail="The parser returned no usable skills from this CV.",
            )

        analysis, resolved_target = build_analysis(skill_names, target_profile)
        summary = {
            "skill_count": len(parsed_cv.get("skills", [])),
            "language_count": len(parsed_cv.get("languages", [])),
            "education_count": len(parsed_cv.get("educations", [])),
            "experience_count": len(parsed_cv.get("experiences", [])),
            "certificate_count": len(parsed_cv.get("certificates", [])),
        }

        return JSONResponse(
            {
                "filename": filename,
                "summary": summary,
                "target_profile_requested": target_profile,
                "target_profile_used": resolved_target,
                "extracted_skill_names": skill_names,
                "parsed_cv": parsed_cv,
                "analysis": analysis,
            }
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        await file.close()
        if temp_path and temp_path.exists():
            temp_path.unlink(missing_ok=True)


class ManualAnalysisRequest(BaseModel):
    skills: list[str]
    target_profile: str = ""

@app.post("/api/analyze_manual")
async def analyze_manual(request: ManualAnalysisRequest) -> JSONResponse:
    if not request.skills:
        raise HTTPException(status_code=400, detail="Skills must be a non-empty list.")
        
    analysis, resolved_target = build_analysis(request.skills, request.target_profile)
    summary = {
        "skill_count": len(request.skills),
        "language_count": 0,
        "education_count": 0,
        "experience_count": 0,
        "certificate_count": 0,
    }
    
    return JSONResponse(
        {
            "filename": "Manual Input",
            "summary": summary,
            "target_profile_requested": request.target_profile,
            "target_profile_used": resolved_target,
            "extracted_skill_names": request.skills,
            "parsed_cv": {"skills": [{"name": s} for s in request.skills]},
            "analysis": analysis,
        }
    )


@app.post("/api/job_match")
async def job_match(request: Request) -> JSONResponse:
    # Score how well candidate skills match a job.
    # Body: {"candidate_skills": [...], "job_skills": [...]}
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Request body must be valid JSON.")

    candidate_skills: list[str] = body.get("candidate_skills", [])
    job_skills: list[str]       = body.get("job_skills", [])

    if not isinstance(candidate_skills, list) or not candidate_skills:
        raise HTTPException(status_code=400, detail="candidate_skills must be a non-empty list.")
    if not isinstance(job_skills, list) or not job_skills:
        raise HTTPException(status_code=400, detail="job_skills must be a non-empty list.")

    ai = get_job_market_ai()
    try:
        result = ai.job_match_score(candidate_skills, job_skills)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return JSONResponse(result)


if __name__ == "__main__":
    try:
        import uvicorn
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install uvicorn to run the app locally.") from exc

    uvicorn.run("your_app:app", host="127.0.0.1", port=8000, reload=True)
