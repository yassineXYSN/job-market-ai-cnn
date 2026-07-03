"""
training/models/config.py — Training hyperparameters and paths
All paths are relative to the training/ directory.
Vocab + weights are written directly to ../model_assets so the app
picks them up automatically without any manual copying.
"""

from dataclasses import dataclass, field
from pathlib import Path

# training/ is the working directory when running train.py
MODEL_ASSETS_DIR = Path("../model_assets")


@dataclass
class ModelConfig:
    # ── Paths ─────────────────────────────────────────────────────────────────
    data_dir:          Path = Path("data")
    raw_dir:           Path = Path("data/raw")
    processed_dir:     Path = MODEL_ASSETS_DIR        # vocab JSONs → model_assets/
    checkpoint_dir:    Path = Path("checkpoints")     # stays in training/
    model_dir:         Path = MODEL_ASSETS_DIR        # .pt weights → model_assets/

    # Main training file (ESCO tech-filtered, 201K records)
    jsonl_files: list = field(default_factory=lambda: [
        "data/tech_dataset.jsonl",
    ])

    # ── Vocabulary ────────────────────────────────────────────────────────────
    # These thresholds produced the current vocab: 2,370 skills / 31 profiles.
    # (36 → 31 after removing legal, developer_experience, sales_manager, other_please_specify, unknown)
    # Change only if you intend to retrain from scratch.
    canonical_only:     bool  = False
    min_skill_freq:     int   = 50
    min_profile_freq:   int   = 200
    max_skills_per_cv:  int   = 40

    # ── Model dimensions ──────────────────────────────────────────────────────
    embed_dim:    int   = 128
    hidden_dim:   int   = 512
    latent_dim:   int   = 64
    n_heads:      int   = 4
    dropout:      float = 0.3

    # ── Training (shared) ─────────────────────────────────────────────────────
    seed:            int   = 42
    batch_size:      int   = 1024
    num_workers:     int   = 0
    pin_memory:      bool  = True
    mixed_precision: bool  = True

    # ── Phase 1 — ProfileClassifier ───────────────────────────────────────────
    clf_lr:              float = 3e-4
    clf_weight_decay:    float = 1e-4
    clf_epochs:          int   = 50
    clf_lr_min:          float = 1e-6
    clf_label_smoothing: float = 0.05

    # ── Phase 2 — SkillVAE ────────────────────────────────────────────────────
    vae_lr:           float = 1e-3
    vae_weight_decay: float = 1e-5
    vae_epochs:       int   = 60
    vae_beta:         float = 1.0
    vae_beta_warmup:  int   = 5
    vae_lr_min:       float = 1e-6

    # ── Evaluation splits ─────────────────────────────────────────────────────
    val_split:  float = 0.10
    test_split: float = 0.05

    # ── Inference ─────────────────────────────────────────────────────────────
    topk_liaison:    int = 10
    topk_upskilling: int = 8
    topk_profiles:   int = 3

    def __post_init__(self):
        for attr in ("data_dir", "raw_dir", "processed_dir", "checkpoint_dir", "model_dir"):
            val = getattr(self, attr)
            if isinstance(val, str):
                setattr(self, attr, Path(val))

    def makedirs(self):
        for attr in ("processed_dir", "checkpoint_dir", "model_dir"):
            getattr(self, attr).mkdir(parents=True, exist_ok=True)
