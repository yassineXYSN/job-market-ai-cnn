# Job Market AI — CNN/VAE Skill Intelligence Engine

A skill-intelligence system that parses a candidate's CV/resume and matches it against a learned
taxonomy of job skills and profiles. It combines a supervised **profile classifier** with a
**skill VAE** (variational autoencoder) trained on job postings, developer surveys, and resume
data, and serves inference through a small FastAPI app.

## Project structure

```
app/                  FastAPI web app (CV upload, parsing, inference UI)
  cv_parser.py        PDF/CV text extraction
  normalizer.py       Skill name normalization / taxonomy mapping
  models/              Model config + inference wrappers used by the app
  requirements.txt     Runtime dependencies for the app

training/             Model training pipeline
  train.py             Full training pipeline (classifier + VAE phases)
  evaluate_model.py     Evaluation / metrics
  get_perclass_f1.py    Per-class F1 scoring
  normalizer.py          Shared skill normalization logic
  models/                Model architecture, dataset loading, config
  scripts/                Data extraction & filtering pipeline (extract_all.py, etc.)
  checkpoints/            Saved model checkpoints (classifier + VAE, best & latest)
  data/                   Training data (raw data is git-ignored, see "Data" below)
  requirements_nn.txt     Training dependencies

model_assets/         Exported production model weights + vocabularies used by the app
docs/                 JobMarketAI_Development_Journey.ipynb — full write-up of the modeling process
Fiche_revision_soutenance.pdf   Project defense / review notes
```

## Setup

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

# For running the app only:
pip install -r app/requirements.txt

# For training / data extraction:
pip install -r training/requirements_nn.txt
pip install -r training/scripts/requirements.txt
```

PyTorch note: install the CUDA build appropriate for your GPU from
[pytorch.org](https://pytorch.org/get-started/locally/) if you want GPU-accelerated training;
the pinned `torch` version above installs the CPU build by default.

## Running the app

```bash
cd app
uvicorn your_app:app --reload
```

The app uses the pre-trained weights in `model_assets/` (`profile_classifier.pt`, `skill_vae.pt`)
and their vocabularies — no training required to try it out.

## Data

Raw training data is **not** included in this repository (large CSV/JSONL files, several exceeding
GitHub's file size limits). To reproduce training, download the following into
`training/data/raw/` with this layout:

```
training/data/raw/
  AI_Resume_Screening.csv
  job_postings/postings.csv          # LinkedIn job postings dataset
  job_skills.csv                     # Companion skills dataset for the postings above
  surveys_2023/survey_results_public.csv   # Stack Overflow Developer Survey 2023
  surveys_2024/survey_results_public.csv   # Stack Overflow Developer Survey 2024
  surveys_2025/survey_results_public.csv   # Stack Overflow Developer Survey 2025
```

These correspond to the public LinkedIn Job Postings dataset and the annual Stack Overflow
Developer Survey results (available on Kaggle / insights.stackoverflow.com). Once the raw data is
in place, generate the merged/filtered training set with:

```bash
cd training
python scripts/extract_all.py
```

This produces `training/data/tech_dataset.jsonl`, which `train.py` consumes.

## Training

```bash
cd training
python train.py                     # train both phases (classifier + VAE)
python train.py --phase 1           # classifier only
python train.py --phase 2           # VAE only
python train.py --resume            # resume from last checkpoint
python train.py --device cpu        # force CPU
```

Checkpoints are written to `training/checkpoints/` (`*_best.pt` / `*_latest.pt`).

## Evaluation

```bash
cd training
python evaluate_model.py
python get_perclass_f1.py
```

## Background

See `docs/JobMarketAI_Development_Journey.ipynb` for the full narrative of the modeling process —
from an initial 1.4M-record broad dataset through domain filtering and taxonomy design to the
final production model.
