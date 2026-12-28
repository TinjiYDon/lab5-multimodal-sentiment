"""Refit the selected model on all 4,000 labelled samples and predict the test set.

Protocol:
    * hyperparameters chosen on validation (best_config.json)
    * refit epochs = median best epoch of the gated+wce validation runs
    * refit on train + validation (all 4000 labelled samples), 3 seeds
    * average softmax probabilities over the 3 seeds, argmax -> label
    * test_without_label.txt order and formatting preserved; only null -> tag

Outputs:
    outputs/test_predictions.txt        submission result file (guid,tag)
    outputs/test_probabilities.csv      per-class probabilities + predicted tag
    outputs/test_prediction_summary.json
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from .data_utils import ROOT, LABELS, load_labeled_split, read_json, save_json
from .engine import HeadConfig, load_feature_matrix, train_head
from .models import build_model, count_parameters


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refit-epochs", type=int, default=None)
    ap.add_argument("--seeds", default="42,1337,2024")
    args = ap.parse_args()
    out_dir = ROOT / "outputs"
    best = read_json(out_dir / "best_config.json")
    sel = best["selected"]
    cfg = HeadConfig(d=sel["d"], hidden=sel["hidden"], dropout=sel["dropout"], lr=sel["lr"],
                     weight_decay=sel["weight_decay"], epochs=sel["epochs"], batch_size=128)

    # Determine refit epochs from the validation runs of the main model:
    # average the validation macro-F1 curve over the three seeds and take the
    # common epoch with the highest mean macro-F1 (ties: earliest epoch).
    # This avoids taking the median of noisy per-seed "best epochs".
    if args.refit_epochs is None:
        histories = []
        for seed in [42, 1337, 2024]:
            p = out_dir / "runs" / f"gated_wce_seed{seed}.json"
            if p.exists():
                histories.append(read_json(p)["history"])
        if histories:
            curve = np.array([[h["val_macro_f1"] for h in hist] for hist in histories], dtype=float)
            mean_curve = curve.mean(axis=0)
            refit_epochs = int(mean_curve.argmax() + 1)
        else:
            refit_epochs = cfg.epochs
    else:
        refit_epochs = args.refit_epochs
    print("refit epochs:", refit_epochs, "of schedule", cfg.epochs, flush=True)

    seeds = [int(s) for s in args.seeds.split(",")]
    train_ids, test_ids, y, tags, _ = load_labeled_split()
    y = np.asarray(y)
    ids, xt, xi = load_feature_matrix(ROOT / "cache" / "text_roberta-base.npz", ROOT / "cache" / "image_clip-b16.npz")
    idx = {g: i for i, g in enumerate(ids)}
    all_train_idx = torch.tensor([idx[g] for g in train_ids], dtype=torch.long)
    test_idx = torch.tensor([idx[g] for g in test_ids], dtype=torch.long)
    xt_tr, xi_tr = xt[all_train_idx], xi[all_train_idx]
    xt_te, xi_te = xt[test_idx], xi[test_idx]
    y_tr = torch.from_numpy(y).long()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    prob_sum = np.zeros((len(test_ids), len(LABELS)), dtype=np.float64)
    per_seed = {}
    # A tiny dummy validation set is only needed for the generic trainer signature;
    # selection=False means it is never used for checkpoint selection.
    xt_dummy, xi_dummy, y_dummy = xt_te[:3], xi_te[:3], np.zeros(3, dtype=np.int64)
    for seed in seeds:
        r = train_head("gated", "wce", seed, xt_tr, xi_tr, y_tr, xt_dummy, xi_dummy, y_dummy,
                       cfg, device, epochs=refit_epochs, selection=False)
        # Rebuild model and load final state to predict test set.
        model = build_model("gated", int(xt.shape[1]), int(xi.shape[1]), d=cfg.d, hidden=cfg.hidden,
                            dropout=cfg.dropout).to(device)
        model.load_state_dict({k: v.to(device) for k, v in r["state_dict"].items()})
        model.eval()
        with torch.inference_mode():
            outs = []
            for s in range(0, xt_te.shape[0], 512):
                logits, _ = model(xt_te[s:s + 512].to(device), xi_te[s:s + 512].to(device))
                outs.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
        probs = np.concatenate(outs, axis=0).astype(np.float64)
        per_seed[str(seed)] = probs
        prob_sum += probs
        counts = np.bincount(probs.argmax(1), minlength=3).tolist()
        print(f"[test] seed {seed}: counts {dict(zip(LABELS, counts))}", flush=True)

    prob_mean = prob_sum / len(seeds)
    pred_ids = prob_mean.argmax(axis=1)
    pred_tags = [LABELS[i] for i in pred_ids]

    out_dir.mkdir(exist_ok=True)
    # 1) submission-format file: same line order as input, only null replaced
    lines = ["guid,tag"]
    for g, tag in zip(test_ids, pred_tags):
        lines.append(f"{g},{tag}")
    (out_dir / "test_predictions.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 2) detailed probabilities
    with (out_dir / "test_probabilities.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["guid", "predicted_tag"] + [f"prob_{l}" for l in LABELS] + [f"seed{seed}_tag" for seed in seeds])
        for i, g in enumerate(test_ids):
            w.writerow([g, pred_tags[i]] + [f"{prob_mean[i, j]:.6f}" for j in range(len(LABELS))]
                       + [LABELS[int(per_seed[str(seed)][i].argmax())] for seed in seeds])

    summary = {
        "model": "gated", "loss": "wce", "refit_on": "all 4000 labelled samples (train + validation)",
        "refit_epochs": refit_epochs, "refit_epoch_rule": "epoch maximizing mean validation macro-F1 over seeds 42/1337/2024 (common epoch)",
        "scheduler_T_max": cfg.epochs, "seeds": seeds,
        "config": {**cfg.__dict__, "n_params": count_parameters(
            build_model("gated", 1536, 1280, d=cfg.d, hidden=cfg.hidden, dropout=cfg.dropout))},
        "n_test": len(test_ids),
        "pred_counts": {LABELS[j]: int((pred_ids == j).sum()) for j in range(3)},
        "mean_max_probability": float(prob_mean.max(axis=1).mean()),
        "per_seed_pred_counts": {str(seed): {LABELS[j]: int((per_seed[str(seed)].argmax(1) == j).sum()) for j in range(3)} for seed in seeds},
        "test_prediction_file": "outputs/test_predictions.txt",
    }
    save_json(summary, out_dir / "test_prediction_summary.json")
    print("test pred counts:", summary["pred_counts"])
    print("saved:", out_dir / "test_predictions.txt")


if __name__ == "__main__":
    main()
