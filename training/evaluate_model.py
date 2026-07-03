"""
evaluate_model.py - Run the trained models on the separate test dataset.

Usage:
  python evaluate_model.py

Derived from train.py to cleanly separate model evaluation and analysis
using the predefined testing split without modifying existing training loops.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from models.config import ModelConfig
from models.dataset import make_dataloaders
from models.architecture import ProfileClassifier, SkillVAE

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

def top_k_accuracy(logits: torch.Tensor, labels: torch.Tensor, k: int = 3) -> float:
    topk_preds = logits.topk(k, dim=-1).indices
    labels = labels.unsqueeze(1).expand_as(topk_preds)
    correct = (topk_preds == labels).float().sum(dim=1)
    return correct.mean().item()

def evaluate_classifier(model, test_loader, device, n_profiles):
    model.eval()
    all_loss, all_acc, all_top3 = 0.0, 0.0, 0.0
    n_batches = 0
    criterion = torch.nn.CrossEntropyLoss()

    print(f"\n--- Evaluating ProfileClassifier on Test Set ({len(test_loader.dataset)} samples) ---")
    t0 = time.time()
    
    val_logits_all = []
    val_labels_all = []

    with torch.no_grad():
        for batch in test_loader:
            idx = batch["skill_indices"].to(device)
            lens = batch["skill_lengths"].to(device)
            lbl = batch["profile_label"].to(device)

            logits, _, _ = model(idx, lens)
            loss = criterion(logits, lbl)

            all_loss += loss.item()
            all_acc += accuracy(logits, lbl)
            all_top3 += top_k_accuracy(logits, lbl, k=3)
            
            val_logits_all.append(logits)
            val_labels_all.append(lbl)
            n_batches += 1

    logits_cat = torch.cat(val_logits_all, dim=0)
    labels_cat = torch.cat(val_labels_all, dim=0)
    final_f1 = macro_f1(logits_cat, labels_cat, n_profiles)

    all_loss /= n_batches
    all_acc /= n_batches
    all_top3 /= n_batches
    t1 = time.time()

    print(f"Time     : {t1 - t0:.2f}s")
    print(f"Loss     : {all_loss:.4f}")
    print(f"Accuracy : {all_acc:.4f} (Top-1)")
    print(f"Top-3 Acc: {all_top3:.4f}")
    print(f"Macro F1 : {final_f1:.4f}")


def evaluate_vae(model, test_loader, device):
    model.eval()
    all_loss, all_recon, all_kl = 0.0, 0.0, 0.0
    n_batches = 0

    print(f"\n--- Evaluating SkillVAE on Test Set ({len(test_loader.dataset)} samples) ---")
    t0 = time.time()

    with torch.no_grad():
        for batch in test_loader:
            skills = batch["skill_onehot"].to(device).float()
            # The dataloader returns 'profile_label' (the index). The VAE expects the one-hot version.
            profile_indices = batch["profile_label"].to(device)
            profile_onehot = F.one_hot(profile_indices, num_classes=model.n_profiles).float()

            recon_logits, mu, logvar = model(skills, profile_onehot)
            loss, recon, kl = model.vae_loss(recon_logits, skills, mu, logvar, beta=1.0)

            all_loss += loss.item()
            all_recon += recon.item()
            all_kl += kl.item()
            n_batches += 1

    all_loss /= n_batches
    all_recon /= n_batches
    all_kl /= n_batches
    t1 = time.time()

    print(f"Time       : {t1 - t0:.2f}s")
    print(f"Total Loss : {all_loss:.4f}")
    print(f"Recon Loss : {all_recon:.4f}")
    print(f"KL Loss    : {all_kl:.4f}")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Use the tech weights explicitly to analyze the retrained model
    cfg = ModelConfig(
        model_dir=Path("models/weights_tech"),
        processed_dir=Path("data/processed_tech")
    )
    
    # Load DataLoaders
    # The models.dataset.make_dataloaders function inherently splits the data 
    # into train, val, and test loaders using the test_split ratio in ModelConfig
    print("Loading datasets and vocabulary (this may take a moment)...")
    train_loader, val_loader, test_loader, dataset = make_dataloaders(cfg)
    n_skills = len(dataset.skill_vocab) - 1
    n_profiles = len(dataset.profile_vocab)
    print(f"Vocabulary -> Skills: {n_skills}, Profiles: {n_profiles}")
    print(f"Dataset    -> Train: {len(train_loader.dataset)} | Val: {len(val_loader.dataset)} | Test: {len(test_loader.dataset)}")

    # 1. Load & Evaluate Classifier
    clf_path = cfg.model_dir / "profile_classifier.pt"
    if clf_path.exists():
        clf = ProfileClassifier(
            vocab_size=n_skills,
            n_profiles=n_profiles,
            embed_dim=cfg.embed_dim,
            hidden_dim=cfg.hidden_dim,
            n_heads=cfg.n_heads,
            dropout=0.0,
        ).to(device)
        ckpt = torch.load(clf_path, map_location="cpu", weights_only=False)
        clf.load_state_dict(ckpt["model"])
        evaluate_classifier(clf, test_loader, device, n_profiles)
    else:
        print(f"\n[Warning] Classifier weights not found at {clf_path}")

    # 2. Load & Evaluate VAE
    vae_path = cfg.model_dir / "skill_vae.pt"
    if vae_path.exists():
        vae = SkillVAE(
            n_skills=n_skills,
            n_profiles=n_profiles,
            hidden_dim=cfg.hidden_dim,
            latent_dim=cfg.latent_dim,
            dropout=0.0,
        ).to(device)
        ckpt = torch.load(vae_path, map_location="cpu", weights_only=False)
        vae.load_state_dict(ckpt["model"])
        evaluate_vae(vae, test_loader, device)
    else:
        print(f"\n[Warning] VAE weights not found at {vae_path}")


if __name__ == "__main__":
    main()