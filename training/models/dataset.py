"""
models/dataset.py - Data loading, normalization, vocabulary, DataLoaders

Pipeline:
1. Scan JSONL files from config.jsonl_files
2. Apply normalizer.normalize_skill_list() to each record's skills
3. Filter vocab by minimum frequency
4. Build skill_vocab  (skill -> int index)
5. Build profile_vocab (profile -> int index)
6. Expose JobDataset (PyTorch Dataset)
7. Factory: make_dataloaders() -> (train, val, test) DataLoaders
            with WeightedRandomSampler to fix class imbalance
"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import (
    DataLoader,
    Dataset,
    WeightedRandomSampler,
    Subset,
)

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from normalizer import normalize_skill_list, get_canonical_vocabulary, SKILL_CATEGORY_MAP, CATEGORY_SKILLS_MAP

from models.config import ModelConfig


# ---------------------------------------------------------------------------
# 1. Vocabulary builder
# ---------------------------------------------------------------------------

def _normalize_worker(args):
    """Worker function: normalize one batch of (raw_skills, profile) pairs."""
    batch = args
    results = []
    for raw_skills, profile in batch:
        if isinstance(raw_skills, str):
            raw_skills = [s.strip() for s in raw_skills.split(",") if s.strip()]
        skills = normalize_skill_list(raw_skills, fuzzy=True)
        if len(skills) >= 2 and profile:
            results.append((skills, profile))
    return results


def build_vocab(cfg: ModelConfig):
    import multiprocessing as mp
    cfg.makedirs()

    # --- Pass 1: read all lines into batches for parallel normalization ---
    n_workers   = max(1, (mp.cpu_count() or 2))
    batch_size  = 2000
    all_batches = []
    current     = []

    for path_str in cfg.jsonl_files:
        path = Path(path_str)
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                raw = record.get("skills", [])
                profile = (record.get("profile") or record.get("label") or "").strip().lower()
                if not profile:
                    continue
                current.append((raw, profile))
                if len(current) >= batch_size:
                    all_batches.append(current)
                    current = []
    if current:
        all_batches.append(current)

    total_raw = sum(len(b) for b in all_batches)
    print(f"[vocab] Read {total_raw:,} raw records — normalizing with {n_workers} workers ...", flush=True)

    # --- Pass 2: parallel normalization ---
    skill_counter   = Counter()
    profile_counter = Counter()
    total_records   = 0
    done_batches    = 0

    with mp.Pool(processes=n_workers) as pool:
        for batch_results in pool.imap_unordered(_normalize_worker, all_batches, chunksize=4):
            for skills, profile in batch_results:
                skill_counter.update(skills)
                profile_counter[profile] += 1
                total_records += 1
            done_batches += 1
            if done_batches % 50 == 0:
                pct = 100 * done_batches / len(all_batches)
                print(f"[vocab] ... {total_records:,} valid records ({pct:.0f}%)", flush=True)

    print(f"[vocab] Scanned {total_records:,} valid records")
    print(f"[vocab] Raw unique skills  : {len(skill_counter):,}")
    print(f"[vocab] Raw unique profiles: {len(profile_counter):,}")

    if cfg.canonical_only:
        canonical_set = set(get_canonical_vocabulary())
        valid_skills = sorted(
            s for s, c in skill_counter.items()
            if c >= cfg.min_skill_freq and s in canonical_set
        )
    else:
        valid_skills = sorted(
            s for s, c in skill_counter.items()
            if c >= cfg.min_skill_freq
        )

    valid_profiles = sorted(
        p for p, c in profile_counter.items()
        if c >= cfg.min_profile_freq
    )

    print(f"[vocab] Skills  after freq>={cfg.min_skill_freq}  : {len(valid_skills):,}")
    print(f"[vocab] Profiles after freq>={cfg.min_profile_freq}: {len(valid_profiles):,}")

    # Index 0 reserved for PAD
    skill_vocab   = {skill: idx + 1 for idx, skill in enumerate(valid_skills)}
    skill_vocab["<PAD>"] = 0
    profile_vocab = {prof: idx for idx, prof in enumerate(valid_profiles)}

    sv_path = cfg.processed_dir / "skill_vocab.json"
    pv_path = cfg.processed_dir / "profile_vocab.json"
    st_path = cfg.processed_dir / "stats.json"

    with sv_path.open("w", encoding="utf-8") as f:
        json.dump(skill_vocab, f, ensure_ascii=False, indent=2)
    with pv_path.open("w", encoding="utf-8") as f:
        json.dump(profile_vocab, f, ensure_ascii=False, indent=2)

    stats = {
        "total_records": total_records,
        "n_skills": len(valid_skills),
        "n_profiles": len(valid_profiles),
        "skill_freq": {s: skill_counter[s] for s in valid_skills},
        "profile_freq": {p: profile_counter[p] for p in valid_profiles},
    }
    with st_path.open("w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(f"[vocab] Saved to {cfg.processed_dir}")
    return skill_vocab, profile_vocab


def load_vocab(cfg: ModelConfig):
    sv_path = cfg.processed_dir / "skill_vocab.json"
    pv_path = cfg.processed_dir / "profile_vocab.json"

    if not sv_path.exists() or not pv_path.exists():
        print("[vocab] Vocab files not found - building now ...")
        return build_vocab(cfg)

    with sv_path.open(encoding="utf-8") as f:
        skill_vocab = json.load(f)
    with pv_path.open(encoding="utf-8") as f:
        profile_vocab = json.load(f)

    print(f"[vocab] Loaded: {len(skill_vocab)-1} skills, {len(profile_vocab)} profiles")
    return skill_vocab, profile_vocab


# ---------------------------------------------------------------------------
# 2. PyTorch Dataset
# ---------------------------------------------------------------------------

class JobDataset(Dataset):
    """
    Each item:
        skill_indices  LongTensor (max_skills_per_cv,)  - padded skill sequence
        skill_onehot   FloatTensor (vocab_size-1,)       - multi-hot (no PAD dim)
        skill_lengths  LongTensor scalar                 - actual number of skills
        profile_label  LongTensor scalar                 - profile class index
    """

    def __init__(self, cfg: ModelConfig, skill_vocab, profile_vocab,
                 augment: bool = False, p_sub: float = 0.20):
        self.cfg          = cfg
        self.skill_vocab  = skill_vocab
        self.profile_vocab = profile_vocab
        self.n_skills     = len(skill_vocab) - 1
        self.max_len      = cfg.max_skills_per_cv
        self.augment      = augment   # enable skill-substitution augmentation
        self.p_sub        = p_sub     # prob of substituting each skill
        # Pre-build per-category alternative lists (only skills in vocab)
        self._cat_alts: dict[str, list[int]] = {}
        for cat, skills in CATEGORY_SKILLS_MAP.items():
            idxs = [skill_vocab[s] for s in skills if s in skill_vocab]
            if len(idxs) > 1:   # need at least 2 skills to swap between
                self._cat_alts[cat] = idxs
        self.records      = []
        self._load()
        self._build_tensor_cache()

    def _build_tensor_cache(self):
        """Pre-build index/label tensors so __getitem__ is a pure tensor slice.
        Skips onehot (too large: N * 38K floats). Onehot built on the fly instead."""
        N = len(self.records)
        print(f"[dataset] Building tensor cache for {N:,} records ...", flush=True)
        idx_arr = torch.zeros(N, self.max_len, dtype=torch.long)
        len_arr = torch.zeros(N, dtype=torch.long)
        lbl_arr = torch.zeros(N, dtype=torch.long)
        for i, (indices, profile_idx) in enumerate(self.records):
            L = min(len(indices), self.max_len)
            idx_arr[i, :L] = torch.tensor(indices[:L], dtype=torch.long)
            len_arr[i]     = L
            lbl_arr[i]     = profile_idx
        self._idx_cache = idx_arr   # (N, max_len)
        self._len_cache = len_arr   # (N,)
        self._lbl_cache = lbl_arr   # (N,)
        mb = (idx_arr.nbytes + len_arr.nbytes + lbl_arr.nbytes) / 1e6
        print(f"[dataset] Tensor cache ready — {mb:.0f} MB in RAM", flush=True)

    def _load(self):
        skipped = 0
        for path_str in self.cfg.jsonl_files:
            path = Path(path_str)
            if not path.exists():
                continue
            with path.open(encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        skipped += 1
                        continue

                    raw_skills = record.get("skills", [])
                    if isinstance(raw_skills, str):
                        raw_skills = [s.strip() for s in raw_skills.split(",") if s.strip()]

                    skills = normalize_skill_list(raw_skills, fuzzy=False)
                    profile = (record.get("profile") or record.get("label") or "").strip().lower()

                    if profile not in self.profile_vocab:
                        skipped += 1
                        continue

                    indices = [
                        self.skill_vocab[s]
                        for s in skills
                        if s in self.skill_vocab
                    ]
                    if len(indices) < 2:
                        skipped += 1
                        continue

                    self.records.append((indices, self.profile_vocab[profile]))

        print(f"[dataset] Loaded {len(self.records):,} records  (skipped {skipped:,})")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        # indices/lengths/labels come from pre-built tensor cache (fast slice)
        skill_lengths = self._len_cache[idx]   # scalar
        profile_label = self._lbl_cache[idx]   # scalar
        L = skill_lengths.item()

        # ── Optional skill-substitution augmentation ──────────────────────
        # For each skill in this sample, with probability p_sub, replace it
        # with a random alternative from the same category that is in vocab.
        # This teaches the model that same-category skills are interchangeable,
        # pulling their embeddings together without any architecture change.
        if self.augment and L > 0 and self._cat_alts:
            raw = self._idx_cache[idx].clone()   # (max_len,)
            for pos in range(L):
                if random.random() >= self.p_sub:
                    continue
                skill_idx = raw[pos].item()
                # reverse-lookup canonical name
                # skill_vocab maps name->idx; build reverse on first use
                if not hasattr(self, '_idx_to_skill'):
                    self._idx_to_skill = {v: k for k, v in self.skill_vocab.items()}
                skill_name = self._idx_to_skill.get(skill_idx)
                if skill_name is None:
                    continue
                cat = SKILL_CATEGORY_MAP.get(skill_name)
                if cat is None:
                    continue
                alts = self._cat_alts.get(cat, [])
                if not alts:
                    continue
                # pick a different skill from same category
                choices = [a for a in alts if a != skill_idx]
                if choices:
                    raw[pos] = random.choice(choices)
            skill_indices = raw
        else:
            skill_indices = self._idx_cache[idx]   # (max_len,)

        # Onehot built on the fly (too large to cache: N * 38K floats)
        skill_onehot = torch.zeros(self.n_skills, dtype=torch.float)
        valid = skill_indices[:L]
        mask  = (valid >= 1) & (valid <= self.n_skills)
        skill_onehot[valid[mask] - 1] = 1.0

        return {
            "skill_indices": skill_indices,
            "skill_onehot":  skill_onehot,
            "skill_lengths": skill_lengths,
            "profile_label": profile_label,
        }

    def class_weights(self):
        n_classes = len(self.profile_vocab)
        counts = torch.zeros(n_classes)
        for _, prof_idx in self.records:
            counts[prof_idx] += 1
        weights = 1.0 / counts.clamp(min=1)
        return weights / weights.sum() * n_classes

    def sample_weights(self):
        n_classes = len(self.profile_vocab)
        counts = [0] * n_classes
        for _, p in self.records:
            counts[p] += 1
        return [1.0 / max(counts[p], 1) for _, p in self.records]


# ---------------------------------------------------------------------------
# 3. DataLoader factory
# ---------------------------------------------------------------------------

def make_dataloaders(cfg: ModelConfig, skill_vocab=None, profile_vocab=None):
    """
    Build train / val / test DataLoaders.
    Returns: train_loader, val_loader, test_loader, full_dataset
    """
    if skill_vocab is None or profile_vocab is None:
        skill_vocab, profile_vocab = load_vocab(cfg)

    # augment controls skill-substitution during training
    _augment = getattr(cfg, 'augment', False)
    dataset = JobDataset(cfg, skill_vocab, profile_vocab, augment=False)  # augment applied to train subset only

    if len(dataset) == 0:
        files_str = "\n".join(f"  {p}" for p in cfg.jsonl_files)
        raise RuntimeError(
            "\n\n[dataset] No records loaded\n"
            "Check that your JSONL files exist and contain 'skills' and 'profile' fields.\n"
            f"Expected files:\n{files_str}\n\n"
            "If you haven't run the extraction pipeline yet:\n"
            "  python scripts/extract_all.py --datasets B C D E --merge\n"
        )

    rng = random.Random(cfg.seed)
    n   = len(dataset)
    indices = list(range(n))
    rng.shuffle(indices)

    n_test  = max(1, int(n * cfg.test_split))
    n_val   = max(1, int(n * cfg.val_split))
    n_train = n - n_val - n_test

    train_idx = indices[:n_train]
    val_idx   = indices[n_train: n_train + n_val]
    test_idx  = indices[n_train + n_val:]

    # Wrap train subset with augmentation if requested
    if _augment:
        train_dataset_aug = JobDataset(cfg, skill_vocab, profile_vocab, augment=True)
        train_set = Subset(train_dataset_aug, train_idx)
    else:
        train_set = Subset(dataset, train_idx)
    val_set   = Subset(dataset, val_idx)
    test_set  = Subset(dataset, test_idx)

    all_weights   = dataset.sample_weights()
    train_weights = [all_weights[i] for i in train_idx]
    sampler = WeightedRandomSampler(
        weights=train_weights,
        num_samples=len(train_weights),
        replacement=True,
    )

    pw = cfg.num_workers > 0   # persistent_workers requires num_workers > 0
    pf = 2 if cfg.num_workers > 0 else None

    train_loader = DataLoader(
        train_set,
        batch_size=cfg.batch_size,
        sampler=sampler,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        drop_last=True,
        persistent_workers=pw,
        prefetch_factor=pf,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=cfg.batch_size * 2,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        persistent_workers=pw,
        prefetch_factor=pf,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=cfg.batch_size * 2,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        persistent_workers=pw,
        prefetch_factor=pf,
    )

    print(f"[dataloader] train={len(train_set):,}  val={len(val_set):,}  test={len(test_set):,}")
    return train_loader, val_loader, test_loader, dataset
