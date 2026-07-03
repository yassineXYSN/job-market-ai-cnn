"""
get_perclass_f1.py — Extract real per-class F1 scores for the ProfileClassifier.

Run from the training/ directory:
    cd training
    python get_perclass_f1.py

Outputs:
  - Top-10 best predicted skills (by F1) with support and F1 score
  - Bottom-10 (for reference)
  - Full CSV: per_class_f1.csv
"""

from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import torch

# Make sure imports work from training/
sys.path.insert(0, str(Path(__file__).resolve().parent))

from models.config import ModelConfig
from models.dataset import make_dataloaders
from models.architecture import ProfileClassifier


def main():
    device = torch.device("cpu")

    cfg = ModelConfig()   # uses default paths (model_assets/ for weights + vocab)

    print("Loading dataset and vocabulary...")
    train_loader, val_loader, test_loader, dataset = make_dataloaders(cfg)
    n_skills   = len(dataset.skill_vocab) - 1
    n_profiles = len(dataset.profile_vocab)
    print(f"Skills: {n_skills}  |  Profiles: {n_profiles}")
    print(f"Test set: {len(test_loader.dataset)} samples")

    # Reverse vocab: index -> label name
    idx_to_profile = {v: k for k, v in dataset.profile_vocab.items()}

    # Load model
    clf_path = cfg.model_dir / "profile_classifier.pt"
    if not clf_path.exists():
        print(f"ERROR: weights not found at {clf_path}")
        sys.exit(1)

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
    clf.eval()

    # Run inference on test set
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in test_loader:
            idx  = batch["skill_indices"].to(device)
            lens = batch["skill_lengths"].to(device)
            lbl  = batch["profile_label"].to(device)
            logits, _, _ = clf(idx, lens)
            all_preds.append(logits.argmax(dim=-1).cpu().numpy())
            all_labels.append(lbl.cpu().numpy())

    preds  = np.concatenate(all_preds)
    labels = np.concatenate(all_labels)

    # Per-class F1, precision, recall, support
    records = []
    for c in range(n_profiles):
        tp = int(((preds == c) & (labels == c)).sum())
        fp = int(((preds == c) & (labels != c)).sum())
        fn = int(((preds != c) & (labels == c)).sum())
        support = int((labels == c).sum())
        prec   = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1     = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        records.append({
            "profile": idx_to_profile[c],
            "support": support,
            "precision": round(prec, 4),
            "recall":    round(rec,  4),
            "f1":        round(f1,   4),
        })

    records.sort(key=lambda x: x["f1"], reverse=True)

    # --- Print top-10 ---
    print("\n" + "="*60)
    print("TOP-10 BEST PREDICTED PROFILES (by F1)")
    print("="*60)
    print(f"{'Profile':<35} {'Support':>8} {'Precision':>10} {'Recall':>8} {'F1':>8}")
    print("-"*60)
    for r in records[:10]:
        print(f"{r['profile']:<35} {r['support']:>8} {r['precision']:>10.4f} {r['recall']:>8.4f} {r['f1']:>8.4f}")

    # --- Print bottom-10 ---
    print("\n" + "="*60)
    print("BOTTOM-10 WORST PREDICTED PROFILES (by F1)")
    print("="*60)
    print(f"{'Profile':<35} {'Support':>8} {'Precision':>10} {'Recall':>8} {'F1':>8}")
    print("-"*60)
    for r in records[-10:]:
        print(f"{r['profile']:<35} {r['support']:>8} {r['precision']:>10.4f} {r['recall']:>8.4f} {r['f1']:>8.4f}")

    # --- Global macro F1 ---
    macro_f1 = np.mean([r["f1"] for r in records])
    print(f"\nMacro F1 (all {n_profiles} profiles): {macro_f1:.4f}")

    # --- Save CSV ---
    csv_path = Path("per_class_f1.csv")
    with csv_path.open("w", encoding="utf-8") as f:
        f.write("profile,support,precision,recall,f1\n")
        for r in records:
            f.write(f"{r['profile']},{r['support']},{r['precision']},{r['recall']},{r['f1']}\n")
    print(f"\nFull results saved to: {csv_path.resolve()}")


if __name__ == "__main__":
    main()
