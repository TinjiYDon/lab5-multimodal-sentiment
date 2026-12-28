"""Small hyperparameter search for the proposed gated fusion head.

Uses seed 42 only and the fixed group-aware validation split. The search space
is deliberately small to avoid over-tuning on the 801-example validation set.

Usage:
    D:\ml-env\lab5\Scripts\python.exe -m src.tune --out outputs/tune_results.csv
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from .data_utils import ROOT, load_labeled_split, make_validation_split, read_texts, save_json, LABELS
from .engine import HeadConfig, train_head, load_feature_matrix


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--text-features", default=str(ROOT / "cache" / "text_roberta-base.npz"))
    ap.add_argument("--image-features", default=str(ROOT / "cache" / "image_clip-b16.npz"))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "tune_results.csv"))
    ap.add_argument("--quick", action="store_true", help="smaller grid for a smoke test")
    args = ap.parse_args()

    train_ids, test_ids, y, tags, _ = load_labeled_split()
    y = np.asarray(y)
    texts = read_texts(train_ids)
    tr, va = make_validation_split(train_ids, y, texts, seed=42)
    ids, xt, xi = load_feature_matrix(Path(args.text_features), Path(args.image_features))
    idx = {g: i for i, g in enumerate(ids)}
    missing = [train_ids[i] for i in np.concatenate([tr, va]) if train_ids[i] not in idx]
    assert not missing, f"missing ids: {missing[:5]}"
    tr_idx = torch.tensor([idx[train_ids[i]] for i in tr], dtype=torch.long)
    va_idx = torch.tensor([idx[train_ids[i]] for i in va], dtype=torch.long)
    xt_tr, xi_tr = xt[tr_idx], xi[tr_idx]
    xt_va, xi_va = xt[va_idx], xi[va_idx]
    y_tr = torch.from_numpy(y[tr]).long()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Small grid. All other settings are fixed across candidates.
    if args.quick:
        grid = [dict(d=256, hidden=256, dropout=0.25, lr=1e-3, weight_decay=1e-2, epochs=40)]
    else:
        grid = []
        for d, hidden in ((256, 256), (256, 128), (128, 256)):
            for dropout in (0.2, 0.4):
                for lr in (1e-3, 3e-4):
                    for wd in (1e-2, 1e-1):
                        grid.append(dict(d=d, hidden=hidden, dropout=dropout, lr=lr, weight_decay=wd, epochs=60))
        # Keep the grid to 16 representative combinations for time/compute sanity.
        grid = grid[:16]

    rows = []
    t0 = time.time()
    for i, cand in enumerate(grid):
        cfg = HeadConfig(d=cand["d"], hidden=cand["hidden"], dropout=cand["dropout"], lr=cand["lr"],
                         weight_decay=cand["weight_decay"], epochs=cand["epochs"], batch_size=128)
        r = train_head("gated", "wce", 42, xt_tr, xi_tr, y_tr, xt_va, xi_va, y[va], cfg, device)
        m = r["metrics"]
        row = {**cand, "seed": 42, "best_epoch": r["best_epoch"], "accuracy": m["accuracy"],
               "macro_f1": m["macro_f1"], "weighted_f1": m["weighted_f1"],
               "pos_f1": m["per_class"]["positive"]["f1"], "neu_f1": m["per_class"]["neutral"]["f1"],
               "neg_f1": m["per_class"]["negative"]["f1"], "n_params": r["n_params"],
               "seconds": r["seconds"]}
        rows.append(row)
        print(f"[{i + 1}/{len(grid)}] {cand} -> acc={m['accuracy']:.4f} macro_f1={m['macro_f1']:.4f} "
              f"neu_f1={m['per_class']['neutral']['f1']:.3f} best_epoch={r['best_epoch']} ({r['seconds']}s)", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    rows_sorted = sorted(rows, key=lambda r: (-r["macro_f1"], -r["accuracy"]))
    best = rows_sorted[0]
    best_cfg = {k: best[k] for k in ("d", "hidden", "dropout", "lr", "weight_decay", "epochs")}
    save_json({"selected": best_cfg, "selection_metric": "validation macro_f1 (seed 42)",
               "val_macro_f1": best["macro_f1"], "val_accuracy": best["accuracy"],
               "best_epoch_seed42": best["best_epoch"], "n_candidates": len(rows),
               "total_seconds": round(time.time() - t0, 1)}, ROOT / "outputs" / "best_config.json")
    print("selected:", best_cfg)
    print("val metrics:", {k: round(best[k], 4) for k in ("accuracy", "macro_f1", "weighted_f1", "pos_f1", "neu_f1", "neg_f1")})


if __name__ == "__main__":
    main()
