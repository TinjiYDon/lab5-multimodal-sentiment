"""Run the full validation experiment matrix.

Models (all on identical frozen features and split):
    text_only | image_only | concat | late_avg | gated
Losses:
    ce  = unweighted cross entropy
    wce = class-weighted cross entropy (inverse frequency, mean weight 1)
Seeds: 42, 1337, 2024 (same group-aware split; only head initialization / order changes)

Usage:
    D:\\ml-env\\lab5\\Scripts\\python.exe -m src.experiments
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from .data_utils import ROOT, LABELS, load_labeled_split, make_validation_split, read_texts, save_json, read_json
from .engine import HeadConfig, class_weights, compute_metrics, load_feature_matrix, train_head
from .models import MODEL_TYPES

SEEDS = [42, 1337, 2024]
LOSSES = ["ce", "wce"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(ROOT / "outputs"))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--epochs", type=int, default=None, help="override epochs (default: from best_config.json)")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    runs_dir = out_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    best = read_json(out_dir / "best_config.json")
    sel = best["selected"]
    cfg = HeadConfig(d=sel["d"], hidden=sel["hidden"], dropout=sel["dropout"], lr=sel["lr"],
                     weight_decay=sel["weight_decay"], epochs=args.epochs or sel["epochs"], batch_size=128)
    print("config:", cfg, flush=True)

    train_ids, test_ids, y, tags, _ = load_labeled_split()
    y = np.asarray(y)
    texts = read_texts(train_ids)
    tr, va = make_validation_split(train_ids, y, texts, seed=42)
    ids, xt, xi = load_feature_matrix(ROOT / "cache" / "text_roberta-base.npz", ROOT / "cache" / "image_clip-b16.npz")
    idx = {g: i for i, g in enumerate(ids)}
    tr_idx = torch.tensor([idx[train_ids[i]] for i in tr], dtype=torch.long)
    va_idx = torch.tensor([idx[train_ids[i]] for i in va], dtype=torch.long)
    xt_tr, xi_tr, xt_va, xi_va = xt[tr_idx], xi[tr_idx], xt[va_idx], xi[va_idx]
    y_tr = torch.from_numpy(y[tr]).long()
    y_va = y[va]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    split_info = {
        "split": "group-aware stratified 80/20 (StratifiedGroupKFold, groups=lowercased exact text)",
        "split_seed": 42, "n_train": int(len(tr)), "n_val": int(len(va)),
        "train_class_counts": {LABELS[i]: int((y[tr] == i).sum()) for i in range(3)},
        "val_class_counts": {LABELS[i]: int((y[va] == i).sum()) for i in range(3)},
        "tr_guids": [int(train_ids[i]) for i in tr], "va_guids": [int(train_ids[i]) for i in va],
        "class_weights_train_fold": [float(v) for v in class_weights(y[tr])],
        "class_weights_full_train": [float(v) for v in class_weights(y)],
        "class_order": list(LABELS),
    }
    save_json(split_info, out_dir / "split_info.json")

    rows = []
    t0 = time.time()
    for loss in LOSSES:
        for model_type in MODEL_TYPES:
            for seed in SEEDS:
                stem = f"{model_type}_{loss}_seed{seed}"
                json_path = runs_dir / f"{stem}.json"
                npz_path = runs_dir / f"{stem}.npz"
                if json_path.exists() and npz_path.exists() and not args.force:
                    rec = read_json(json_path)
                    print(f"[skip] {stem} exists", flush=True)
                else:
                    r = train_head(model_type, loss, seed, xt_tr, xi_tr, y_tr, xt_va, xi_va, y_va, cfg, device)
                    rec = {"model_type": model_type, "loss": loss, "seed": seed,
                           "config": {**cfg.__dict__, "n_params": r["n_params"]},
                           "metrics": r["metrics"], "best_epoch": r["best_epoch"],
                           "seconds": r["seconds"], "history": r["history"],
                           "n_params": r["n_params"]}
                    save_json(rec, json_path)
                    arrays = {"probs_val": r["probs_val"],
                              "val_guids": np.array([train_ids[i] for i in va], dtype=np.int64),
                              "y_val": y_va.astype(np.int64)}
                    if r["gates_val"] is not None:
                        arrays["gates_val"] = r["gates_val"]
                    np.savez_compressed(npz_path, **arrays)
                    m = rec["metrics"]
                    print(f"[run] {stem}: acc={m['accuracy']:.4f} macro_f1={m['macro_f1']:.4f} "
                          f"best_epoch={rec['best_epoch']} ({r['seconds']}s)", flush=True)
                m = rec["metrics"]
                rows.append({"model_type": model_type, "loss": loss, "seed": seed,
                             "best_epoch": rec["best_epoch"], "n_params": rec["n_params"],
                             "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
                             "weighted_f1": m["weighted_f1"], "log_loss": m["log_loss"],
                             "positive_f1": m["per_class"]["positive"]["f1"],
                             "neutral_f1": m["per_class"]["neutral"]["f1"],
                             "negative_f1": m["per_class"]["negative"]["f1"],
                             "positive_recall": m["per_class"]["positive"]["recall"],
                             "neutral_recall": m["per_class"]["neutral"]["recall"],
                             "negative_recall": m["per_class"]["negative"]["recall"]})

    # ---- aggregate mean / std across seeds ----
    metric_cols = ["accuracy", "macro_f1", "weighted_f1", "log_loss",
                   "positive_f1", "neutral_f1", "negative_f1",
                   "positive_recall", "neutral_recall", "negative_recall", "best_epoch"]
    summary = []
    for loss in LOSSES:
        for model_type in MODEL_TYPES:
            sub = [r for r in rows if r["loss"] == loss and r["model_type"] == model_type]
            assert len(sub) == len(SEEDS), (loss, model_type, len(sub))
            agg = {"model_type": model_type, "loss": loss, "n_seeds": len(sub),
                   "n_params": sub[0]["n_params"]}
            for col in metric_cols:
                vals = np.array([r[col] for r in sub], dtype=float)
                agg[f"{col}_mean"] = float(vals.mean())
                agg[f"{col}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
            summary.append(agg)

    with (out_dir / "runs_raw.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    with (out_dir / "results_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader(); w.writerows(summary)
    save_json({"config": cfg.__dict__, "seeds": SEEDS, "summary": summary,
               "total_seconds": round(time.time() - t0, 1)}, out_dir / "results_summary.json")

    print("\n=== summary (mean ± std over %d seeds) ===" % len(SEEDS))
    for row in summary:
        print(f"{row['model_type']:>10s} {row['loss']:>3s} | acc {row['accuracy_mean']:.4f}±{row['accuracy_std']:.4f} "
              f"| macroF1 {row['macro_f1_mean']:.4f}±{row['macro_f1_std']:.4f} "
              f"| P {row['positive_f1_mean']:.3f} N0 {row['neutral_f1_mean']:.3f} Neg {row['negative_f1_mean']:.3f} "
              f"| params {row['n_params']}")
    print("saved:", out_dir / "results_summary.csv")


if __name__ == "__main__":
    main()
