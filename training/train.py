"""
train.py - Full training pipeline (Phase 1: ProfileClassifier, Phase 2: SkillVAE)

Usage:
  python train.py                        # train both phases
  python train.py --resume               # resume from checkpoint
  python train.py --phase 1              # classifier only
  python train.py --phase 2              # VAE only
  python train.py --rebuild_vocab        # force vocab rebuild
  python train.py --batch_size 512 --clf_epochs 20
  python train.py --device cpu           # override device
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from models.config import ModelConfig
from models.dataset import load_vocab, make_dataloaders, build_vocab
from models.architecture import ProfileClassifier, SkillVAE
from normalizer import SKILL_CATEGORY_MAP, CATEGORY_SKILLS_MAP


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    return (logits.argmax(dim=-1) == labels).float().mean().item()


def macro_f1(logits: torch.Tensor, labels: torch.Tensor, n_classes: int) -> float:
    preds = logits.argmax(dim=-1).cpu().numpy()
    truth = labels.cpu().numpy()
    tp = np.zeros(n_classes)
    fp = np.zeros(n_classes)
    fn = np.zeros(n_classes)
    for c in range(n_classes):
        tp[c] = ((preds == c) & (truth == c)).sum()
        fp[c] = ((preds == c) & (truth != c)).sum()
        fn[c] = ((preds != c) & (truth == c)).sum()
    precision = tp / np.maximum(tp + fp, 1)
    recall    = tp / np.maximum(tp + fn, 1)
    f1        = 2 * precision * recall / np.maximum(precision + recall, 1e-8)
    return float(f1.mean())


def save_checkpoint(path: Path, state: dict):
    import os
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)  # atomic overwrite on both Windows and Linux


def load_checkpoint(path: Path, model, optimizer, scheduler, scaler):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])
    scaler.load_state_dict(ckpt["scaler"])
    return ckpt["epoch"], ckpt.get("best_metric", 0.0)




# ---------------------------------------------------------------------------
# Skill category contrastive loss
# ---------------------------------------------------------------------------

def skill_contrastive_loss(
    embedding_table: torch.Tensor,   # (vocab_size, embed_dim) — raw (not L2-normd)
    skill_vocab: dict,
    n_pairs: int = 256,
    margin: float = 0.0,
) -> torch.Tensor:
    """
    Soft contrastive loss that pulls same-category skill embeddings together.

    For each sampled same-category pair (i, j):
        loss += 1 - cos_sim(emb_i, emb_j)   [want similarity -> 1]

    This regularises the embedding space so that skills like Flask/FastAPI
    or SQL/MongoDB end up geometrically close, making cosine-similarity-based
    job matching more meaningful.

    Parameters
    ----------
    embedding_table : raw embedding weight matrix (before L2 norm)
    skill_vocab     : {skill_name: int_index} (index 0 = PAD, skills start at 1)
    n_pairs         : number of same-category pairs to sample per call
    margin          : minimum cosine similarity to enforce (0 = just maximise sim)

    Returns
    -------
    Scalar loss tensor (0.0 if no categorised pairs found in vocab).
    """
    device = embedding_table.device

    # Build list of (idx_a, idx_b) same-category pairs from the vocab
    all_pairs: list[tuple[int, int]] = []
    for cat, cat_skills in CATEGORY_SKILLS_MAP.items():
        in_vocab = [skill_vocab[s] for s in cat_skills if s in skill_vocab]
        if len(in_vocab) < 2:
            continue
        for i in range(len(in_vocab)):
            for j in range(i + 1, len(in_vocab)):
                all_pairs.append((in_vocab[i], in_vocab[j]))

    if not all_pairs:
        return torch.tensor(0.0, device=device)

    # Sample n_pairs (with replacement if needed)
    import random as _random
    sampled = _random.choices(all_pairs, k=min(n_pairs, len(all_pairs)))

    idx_a = torch.tensor([p[0] - 1 for p in sampled], dtype=torch.long, device=device)
    idx_b = torch.tensor([p[1] - 1 for p in sampled], dtype=torch.long, device=device)

    emb_a = F.normalize(embedding_table[idx_a], dim=-1)
    emb_b = F.normalize(embedding_table[idx_b], dim=-1)

    cos_sim = (emb_a * emb_b).sum(dim=-1)          # (n_pairs,)
    loss    = F.relu(margin - cos_sim).mean()       # push cos_sim -> 1

    return loss


# ---------------------------------------------------------------------------
# Phase 1 - ProfileClassifier
# ---------------------------------------------------------------------------

def train_classifier(cfg, train_loader, val_loader, dataset, device, resume=False, alpha_cat=0.10):
    n_skills   = len(dataset.skill_vocab) - 1
    n_profiles = len(dataset.profile_vocab)

    model = ProfileClassifier(
        vocab_size=n_skills,
        n_profiles=n_profiles,
        embed_dim=cfg.embed_dim,
        hidden_dim=cfg.hidden_dim,
        n_heads=cfg.n_heads,
        dropout=cfg.dropout,
    ).to(device)

    class_w   = dataset.class_weights().to(device)
    criterion = nn.CrossEntropyLoss(weight=class_w, label_smoothing=cfg.clf_label_smoothing)
    optimizer = AdamW(model.parameters(), lr=cfg.clf_lr, weight_decay=cfg.clf_weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.clf_epochs, eta_min=cfg.clf_lr_min)
    scaler    = GradScaler(enabled=cfg.mixed_precision)

    ckpt_latest = cfg.checkpoint_dir / "clf_latest.pt"
    ckpt_best   = cfg.checkpoint_dir / "clf_best.pt"
    start_epoch = 0
    best_f1     = 0.0

    if resume and ckpt_latest.exists():
        start_epoch, best_f1 = load_checkpoint(ckpt_latest, model, optimizer, scheduler, scaler)
        print(f"[clf] Resumed from epoch {start_epoch}, best_f1={best_f1:.4f}")

    amp_type = "cuda" if device.type == "cuda" else "cpu"

    for epoch in range(start_epoch, cfg.clf_epochs):
        model.train()
        t0 = time.time()
        train_loss = train_acc = 0.0
        n_batches  = 0

        for batch in train_loader:
            idx  = batch["skill_indices"].to(device)
            lens = batch["skill_lengths"].to(device)
            lbl  = batch["profile_label"].to(device)

            optimizer.zero_grad(set_to_none=True)
            with autocast(device_type=amp_type, enabled=cfg.mixed_precision):
                logits, _, _ = model(idx, lens)
                loss = criterion(logits, lbl)

            # Category contrastive loss — pulls same-category skill
            # embeddings together so cosine similarity reflects real skill proximity
            if alpha_cat > 0:
                cat_loss = skill_contrastive_loss(
                    model.encoder.embedding.weight,
                    dataset.skill_vocab,
                )
                loss = loss + alpha_cat * cat_loss

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item()
            train_acc  += accuracy(logits.detach(), lbl)
            n_batches  += 1

        scheduler.step()
        train_loss /= n_batches
        train_acc  /= n_batches

        # Validate
        model.eval()
        val_logits_all = []
        val_labels_all = []

        with torch.no_grad():
            for batch in val_loader:
                idx  = batch["skill_indices"].to(device)
                lens = batch["skill_lengths"].to(device)
                lbl  = batch["profile_label"].to(device)
                with autocast(device_type=amp_type, enabled=cfg.mixed_precision):
                    logits, _, _ = model(idx, lens)
                val_logits_all.append(logits.cpu().float())
                val_labels_all.append(lbl.cpu())

        val_logits = torch.cat(val_logits_all)
        val_labels = torch.cat(val_labels_all)
        val_acc = accuracy(val_logits, val_labels)
        val_f1  = macro_f1(val_logits, val_labels, n_profiles)
        lr_now  = scheduler.get_last_lr()[0]

        print(
            f"[clf] ep {epoch+1:03d}/{cfg.clf_epochs}  "
            f"loss={train_loss:.4f}  train_acc={train_acc:.3f}  "
            f"val_acc={val_acc:.3f}  val_f1={val_f1:.3f}  "
            f"lr={lr_now:.2e}  t={time.time()-t0:.1f}s"
        )

        state = {
            "epoch": epoch + 1,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "best_metric": best_f1,
            "val_f1": val_f1,
            "n_skills": n_skills,
            "n_profiles": n_profiles,
            "cfg": cfg.__dict__,
        }
        save_checkpoint(ckpt_latest, state)

        if val_f1 > best_f1:
            best_f1 = val_f1
            state["best_metric"] = best_f1
            save_checkpoint(ckpt_best, state)
            print(f"  * New best classifier f1={best_f1:.4f}")

    print(f"\n[clf] Done. Best val F1: {best_f1:.4f}")
    out = cfg.model_dir / "profile_classifier.pt"
    cfg.model_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "n_skills": n_skills,
                "n_profiles": n_profiles, "cfg": cfg.__dict__}, out)
    print(f"[clf] Saved -> {out}")
    return model


# ---------------------------------------------------------------------------
# Phase 2 - SkillVAE
# ---------------------------------------------------------------------------

def train_vae(cfg, train_loader, val_loader, dataset, device, resume=False):
    n_skills   = len(dataset.skill_vocab) - 1
    n_profiles = len(dataset.profile_vocab)

    model = SkillVAE(
        n_skills=n_skills,
        n_profiles=n_profiles,
        hidden_dim=cfg.hidden_dim,
        latent_dim=cfg.latent_dim,
        dropout=cfg.dropout,
    ).to(device)

    optimizer = AdamW(model.parameters(), lr=cfg.vae_lr, weight_decay=cfg.vae_weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.vae_epochs, eta_min=cfg.vae_lr_min)
    scaler    = GradScaler(enabled=cfg.mixed_precision)

    ckpt_latest   = cfg.checkpoint_dir / "vae_latest.pt"
    ckpt_best     = cfg.checkpoint_dir / "vae_best.pt"
    start_epoch   = 0
    best_val_loss = float("inf")

    if resume and ckpt_latest.exists():
        start_epoch, neg_loss = load_checkpoint(ckpt_latest, model, optimizer, scheduler, scaler)
        best_val_loss = -neg_loss if neg_loss < 0 else neg_loss
        print(f"[vae] Resumed from epoch {start_epoch}, best_val_loss={best_val_loss:.4f}")

    amp_type   = "cuda" if device.type == "cuda" else "cpu"
    profile_eye = torch.eye(n_profiles, device=device)

    for epoch in range(start_epoch, cfg.vae_epochs):
        beta = cfg.vae_beta * min(1.0, (epoch + 1) / max(cfg.vae_beta_warmup, 1))

        model.train()
        t0 = time.time()
        total_loss = recon_total = kl_total = 0.0
        n_batches  = 0

        for batch in train_loader:
            onehot = batch["skill_onehot"].to(device)
            lbl    = batch["profile_label"].to(device)
            prof   = profile_eye[lbl]

            optimizer.zero_grad(set_to_none=True)
            with autocast(device_type=amp_type, enabled=cfg.mixed_precision):
                recon_logits, mu, logvar = model(onehot, prof)
                loss, recon, kl = SkillVAE.vae_loss(recon_logits, onehot, mu, logvar, beta)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            total_loss  += loss.item()
            recon_total += recon.item()
            kl_total    += kl.item()
            n_batches   += 1

        scheduler.step()
        total_loss  /= n_batches
        recon_total /= n_batches
        kl_total    /= n_batches

        # Validate
        model.eval()
        val_loss_sum = 0.0
        val_batches  = 0

        with torch.no_grad():
            for batch in val_loader:
                onehot = batch["skill_onehot"].to(device)
                lbl    = batch["profile_label"].to(device)
                prof   = profile_eye[lbl]
                with autocast(device_type=amp_type, enabled=cfg.mixed_precision):
                    recon_logits, mu, logvar = model(onehot, prof)
                    loss, _, _ = SkillVAE.vae_loss(recon_logits, onehot, mu, logvar, beta)
                val_loss_sum += loss.item()
                val_batches  += 1

        val_loss = val_loss_sum / max(val_batches, 1)
        lr_now   = scheduler.get_last_lr()[0]

        print(
            f"[vae] ep {epoch+1:03d}/{cfg.vae_epochs}  "
            f"loss={total_loss:.4f}  recon={recon_total:.4f}  kl={kl_total:.4f}  "
            f"val={val_loss:.4f}  beta={beta:.3f}  lr={lr_now:.2e}  t={time.time()-t0:.1f}s"
        )

        state = {
            "epoch": epoch + 1,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "best_metric": -val_loss,
            "val_loss": val_loss,
            "n_skills": n_skills,
            "n_profiles": n_profiles,
            "cfg": cfg.__dict__,
        }
        save_checkpoint(ckpt_latest, state)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(ckpt_best, state)
            print(f"  * New best VAE val_loss={best_val_loss:.4f}")

    print(f"\n[vae] Done. Best val loss: {best_val_loss:.4f}")
    out = cfg.model_dir / "skill_vae.pt"
    cfg.model_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "n_skills": n_skills,
                "n_profiles": n_profiles, "cfg": cfg.__dict__}, out)
    print(f"[vae] Saved -> {out}")
    return model


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Train Job Market AI")
    p.add_argument("--phase", type=int, choices=[0, 1, 2], default=0,
                   help="0=both (default), 1=classifier only, 2=VAE only")
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--jsonl",
        nargs="+",
        default=None,
        help="Optional JSONL dataset path(s) to train on instead of config defaults",
    )
    p.add_argument("--processed_dir", type=str, default=None,
                   help="Optional processed/vocab output directory")
    p.add_argument("--checkpoint_dir", type=str, default=None,
                   help="Optional checkpoint output directory")
    p.add_argument("--model_dir", type=str, default=None,
                   help="Optional trained-model output directory")
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--clf_epochs", type=int, default=None)
    p.add_argument("--vae_epochs", type=int, default=None)
    p.add_argument("--embed_dim", type=int, default=None)
    p.add_argument("--hidden_dim", type=int, default=None)
    p.add_argument("--latent_dim", type=int, default=None)
    p.add_argument("--no_amp", action="store_true")
    p.add_argument("--device", type=str, default="auto",
                   help="auto (default) | cuda | cuda:0 | cpu")
    p.add_argument("--rebuild_vocab", action="store_true")
    p.add_argument("--augment", action="store_true",
                   help="Enable skill-substitution augmentation during training")
    p.add_argument("--alpha_cat", type=float, default=0.10,
                   help="Weight for skill-category contrastive loss (0 = disabled)")
    return p.parse_args()


def _resolve_device(requested: str, cfg: ModelConfig) -> torch.device:
    if requested != "auto":
        dev = torch.device(requested)
        if dev.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "\nCUDA requested but not available. Your venv likely has CPU-only PyTorch.\n"
                "Reinstall with CUDA 12.4 support (required for RTX 5070):\n"
                "  pip uninstall torch torchvision torchaudio\n"
                "  pip install torch torchvision torchaudio "
                "--index-url https://download.pytorch.org/whl/cu124\n"
            )
        return dev

    if torch.cuda.is_available():
        return torch.device("cuda")

    print(
        "\n[WARNING] CUDA not available - running on CPU.\n"
        "To use your RTX 5070, reinstall PyTorch with CUDA 12.4:\n"
        "  pip uninstall torch torchvision torchaudio\n"
        "  pip install torch torchvision torchaudio "
        "--index-url https://download.pytorch.org/whl/cu124\n"
    )
    cfg.mixed_precision = False
    return torch.device("cpu")


def main():
    args = parse_args()
    cfg  = ModelConfig()

    if args.jsonl:
        cfg.jsonl_files = args.jsonl
    if args.processed_dir:
        cfg.processed_dir = Path(args.processed_dir)
    if args.checkpoint_dir:
        cfg.checkpoint_dir = Path(args.checkpoint_dir)
    if args.model_dir:
        cfg.model_dir = Path(args.model_dir)
    if args.batch_size:  cfg.batch_size  = args.batch_size
    if args.clf_epochs:  cfg.clf_epochs  = args.clf_epochs
    if args.vae_epochs:  cfg.vae_epochs  = args.vae_epochs
    if args.embed_dim:   cfg.embed_dim   = args.embed_dim
    if args.hidden_dim:  cfg.hidden_dim  = args.hidden_dim
    if args.latent_dim:  cfg.latent_dim  = args.latent_dim
    if args.no_amp:      cfg.mixed_precision = False

    cfg.makedirs()
    cfg.augment = args.augment   # passed to make_dataloaders via cfg
    set_seed(cfg.seed)

    device = _resolve_device(args.device, cfg)
    print(f"[main] Device: {device}")
    if device.type == "cuda":
        print(f"       GPU:  {torch.cuda.get_device_name(device)}")
        vram = torch.cuda.get_device_properties(device).total_memory / 1e9
        print(f"       VRAM: {vram:.1f} GB")
        print(f"       AMP:  {cfg.mixed_precision}")

    if args.rebuild_vocab:
        skill_vocab, profile_vocab = build_vocab(cfg)
    else:
        skill_vocab, profile_vocab = load_vocab(cfg)

    train_loader, val_loader, test_loader, dataset = make_dataloaders(
        cfg, skill_vocab, profile_vocab
    )

    print(f"[main] Skills: {len(skill_vocab)-1},  Profiles: {len(profile_vocab)}")
    print(f"[main] embed={cfg.embed_dim}  hidden={cfg.hidden_dim}  "
          f"latent={cfg.latent_dim}  batch={cfg.batch_size}  amp={cfg.mixed_precision}")

    if args.phase in (0, 1):
        print("\n" + "="*60)
        print("PHASE 1 - ProfileClassifier")
        print("="*60)
        train_classifier(cfg, train_loader, val_loader, dataset, device, resume=args.resume, alpha_cat=args.alpha_cat)

    if args.phase in (0, 2):
        print("\n" + "="*60)
        print("PHASE 2 - SkillVAE")
        print("="*60)
        train_vae(cfg, train_loader, val_loader, dataset, device, resume=args.resume)

    print("\n[main] All done.")


if __name__ == "__main__":
    main()
