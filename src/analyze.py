"""Analysis, figures and error inspection for the reported experiments.

Reads outputs/runs/*.json|npz produced by src.experiments and writes:
    outputs/figures/model_comparison.png
    outputs/figures/confusion_matrix.png
    outputs/figures/gate_weights.png
    outputs/analysis_summary.json
    outputs/bad_cases.csv
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch

from .data_utils import LABELS, ROOT, load_labeled_split, make_validation_split, read_json, read_texts, save_json
from .engine import compute_metrics, predict_probs, load_feature_matrix
from .models import build_model

OUT = ROOT / "outputs"
RUNS = OUT / "runs"
FIG = OUT / "figures"
SEEDS = [42, 1337, 2024]
MODEL_ORDER = ["text_only", "image_only", "late_avg", "concat", "gated"]
MODEL_LABEL = {"text_only": "Text only", "image_only": "Image only", "late_avg": "Late avg",
               "concat": "Concat", "gated": "Gated (ours)"}


def load_run(model, loss, seed):
    return (read_json(RUNS / f"{model}_{loss}_seed{seed}.json"),
            np.load(RUNS / f"{model}_{loss}_seed{seed}.npz"))


def setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    names = [f.name for f in font_manager.fontManager.ttflist]
    cjk = next((n for n in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "WenQuanYi Micro Hei") if n in names), None)
    if cjk:
        plt.rcParams["font.sans-serif"] = [cjk, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return plt, cjk


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    train_ids, test_ids, y, tags, _ = load_labeled_split()
    y = np.asarray(y)
    texts = read_texts(train_ids)
    tr, va = make_validation_split(train_ids, y, texts, seed=42)
    y_va = y[va]
    va_guids = [train_ids[i] for i in va]

    summary = read_json(OUT / "results_summary.json")
    cfg = summary["config"]

    # ---------- ensemble (3-seed probability average) metrics ----------
    ens = {}
    ens_probs = {}
    for loss in ("ce", "wce"):
        for model in MODEL_ORDER:
            ps = []
            for seed in SEEDS:
                _, z = load_run(model, loss, seed)
                ps.append(z["probs_val"])
            mean_p = np.mean(ps, axis=0)
            ens_probs[(model, loss)] = mean_p
            ens[f"{model}_{loss}"] = compute_metrics(y_va, mean_p)

    # ---------- gates ----------
    gates_all = []
    for seed in SEEDS:
        _, z = load_run("gated", "wce", seed)
        gates_all.append(z["gates_val"])
    gates_mean = np.mean(gates_all, axis=0)
    g_text = gates_mean[:, 0]
    gate_stats = {
        "mean_g_text": float(g_text.mean()), "std_g_text": float(g_text.std()),
        "min_g_text": float(g_text.min()), "max_g_text": float(g_text.max()),
        "q25_g_text": float(np.quantile(g_text, 0.25)), "median_g_text": float(np.median(g_text)),
        "q75_g_text": float(np.quantile(g_text, 0.75)),
        "mean_g_text_by_true_class": {LABELS[c]: float(g_text[y_va == c].mean()) for c in range(3)},
        "mean_g_text_by_pred_class": {LABELS[c]: float(g_text[ens_probs[("gated", "wce")].argmax(1) == c].mean()) for c in range(3)},
    }
    text_correct = ens_probs[("text_only", "wce")].argmax(1) == y_va
    fusion_correct = ens_probs[("gated", "wce")].argmax(1) == y_va
    gate_stats["mean_g_text_text_only_correct"] = float(g_text[text_correct].mean())
    gate_stats["mean_g_text_text_only_wrong"] = float(g_text[~text_correct].mean())
    gate_stats["mean_g_text_fusion_correct"] = float(g_text[fusion_correct].mean())
    gate_stats["mean_g_text_fusion_wrong"] = float(g_text[~fusion_correct].mean())
    gate_stats["corr_g_text_with_text_correct"] = float(np.corrcoef(g_text, text_correct.astype(float))[0, 1])

    # ---------- modality complementarity (WCE, 3-seed ensemble probabilities) ----------
    text_ok = ens_probs[("text_only", "wce")].argmax(1) == y_va
    image_ok = ens_probs[("image_only", "wce")].argmax(1) == y_va
    gated_ok = ens_probs[("gated", "wce")].argmax(1) == y_va
    concat_ok = ens_probs[("concat", "wce")].argmax(1) == y_va
    complement = {
        "text_only_acc": float(text_ok.mean()), "image_only_acc": float(image_ok.mean()),
        "both_correct": int((text_ok & image_ok).sum()),
        "only_text_correct": int((text_ok & ~image_ok).sum()),
        "only_image_correct": int((~text_ok & image_ok).sum()),
        "both_wrong": int((~text_ok & ~image_ok).sum()),
        "gated_correct_on_both_wrong": int((~text_ok & ~image_ok & gated_ok).sum()),
        "gated_correct_on_only_text": int((text_ok & ~image_ok & gated_ok).sum()),
        "gated_correct_on_only_image": int((~text_ok & image_ok & gated_ok).sum()),
        "gated_total_correct": int(gated_ok.sum()), "concat_total_correct": int(concat_ok.sum()),
        "n_val": len(y_va),
    }

    # save text/sample-level bad cases for inspection (gated wce ensemble)
    p_main = ens_probs[("gated", "wce")]
    pred_main = p_main.argmax(1)
    p_t = ens_probs[("text_only", "wce")].argmax(1)
    p_i = ens_probs[("image_only", "wce")].argmax(1)
    rows = []
    for k in range(len(y_va)):
        if pred_main[k] == y_va[k]:
            continue
        rows.append({"guid": va_guids[k], "true": LABELS[y_va[k]], "pred": LABELS[pred_main[k]],
                     "prob_positive": round(float(p_main[k, 0]), 4), "prob_neutral": round(float(p_main[k, 1]), 4),
                     "prob_negative": round(float(p_main[k, 2]), 4),
                     "g_text": round(float(g_text[k]), 3), "text_only_pred": LABELS[p_t[k]],
                     "image_only_pred": LABELS[p_i[k]], "text": texts[va_guids[k]], "has_hash": "#" in texts[va_guids[k]]})
    rows.sort(key=lambda r: -max(r["prob_positive"], r["prob_neutral"], r["prob_negative"]))
    with (OUT / "bad_cases.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    # save val probabilities for potential later use
    np.savez_compressed(OUT / "val_ensemble_probs.npz", y_val=y_va, val_guids=np.array(va_guids),
                        **{f"{m}_{l}": ens_probs[(m, l)] for m in MODEL_ORDER for l in ("ce", "wce")})

    analysis = {"ensemble_val_metrics": ens, "gate_stats": gate_stats, "complementarity": complement,
                "n_val": int(len(y_va)), "n_bad_cases_gated_wce": len(rows),
                "validation_guids_order": va_guids}
    save_json(analysis, OUT / "analysis_summary.json")

    # ================= figures =================
    plt, cjk = setup_matplotlib()

    # 1) model comparison: macro-F1 mean ± std (3 seeds)
    rows_sum = summary["summary"]
    fig, ax = plt.subplots(figsize=(7.2, 3.2), dpi=220)
    x = np.arange(len(MODEL_ORDER)); width = 0.36
    for j, (loss, color, name) in enumerate((("ce", "#8fb8de", "CE"), ("wce", "#e07a5f", "Weighted CE"))):
        means = [next(r["macro_f1_mean"] for r in rows_sum if r["model_type"] == m and r["loss"] == loss) for m in MODEL_ORDER]
        stds = [next(r["macro_f1_std"] for r in rows_sum if r["model_type"] == m and r["loss"] == loss) for m in MODEL_ORDER]
        bars = ax.bar(x + (j - 0.5) * width, means, width, yerr=stds, capsize=3, color=color, label=name,
                      error_kw={"elinewidth": 1, "ecolor": "#333333"})
        for b, v in zip(bars, means):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.002, f"{v:.3f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels([MODEL_LABEL[m] for m in MODEL_ORDER], fontsize=8)
    ax.set_ylabel("Validation Macro-F1", fontsize=9); ax.set_ylim(0.55, 0.69)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=0.25); ax.set_axisbelow(True)
    ax.set_title("Validation macro-F1 (mean ± std over 3 seeds)", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / "model_comparison.png"); plt.close(fig)

    # 2) confusion matrix of proposed model (3-seed averaged probabilities on validation)
    cm = np.array(ens["gated_wce"]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(3.5, 3.1), dpi=220)
    im = ax.imshow(cm, cmap="Blues")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=10,
                    color="white" if cm[i, j] > cm.max() * 0.55 else "black")
    ax.set_xticks(range(3)); ax.set_yticks(range(3))
    ax.set_xticklabels(["Pos", "Neu", "Neg"], fontsize=8); ax.set_yticklabels(["Pos", "Neu", "Neg"], fontsize=8)
    ax.set_xlabel("Predicted", fontsize=9); ax.set_ylabel("True", fontsize=9)
    ax.set_title("Gated + weighted CE (val, 3-seed mean prob.)", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout(); fig.savefig(FIG / "confusion_matrix.png"); plt.close(fig)

    # 3) gate weights by true class (boxplots, averaged over seeds per sample)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), dpi=220)
    data = [g_text[y_va == c] for c in range(3)]
    bp = axes[0].boxplot(data, patch_artist=True, widths=0.5)
    for patch, color in zip(bp["boxes"], ["#8fb8de", "#f2cc8f", "#e07a5f"]):
        patch.set_facecolor(color); patch.set_alpha(0.8)
    axes[0].set_xticklabels(["Positive", "Neutral", "Negative"], fontsize=8)
    axes[0].set_ylabel("Gate weight on text  $g_t$", fontsize=9)
    axes[0].set_title("Gate weight by true class", fontsize=9)
    axes[0].grid(axis="y", alpha=0.25); axes[0].set_axisbelow(True)
    for idx, c in enumerate(range(3)):
        axes[0].text(idx + 1, data[idx].mean(), f"{data[idx].mean():.3f}", ha="center", va="bottom", fontsize=7)
    d2 = [g_text[text_correct], g_text[~text_correct]]
    bp = axes[1].boxplot(d2, patch_artist=True, widths=0.5)
    for patch, color in zip(bp["boxes"], ["#81b29a", "#e07a5f"]):
        patch.set_facecolor(color); patch.set_alpha(0.8)
    axes[1].set_xticklabels(["Text-only correct", "Text-only wrong"], fontsize=8)
    axes[1].set_title("Gate weight vs text-only correctness", fontsize=9)
    axes[1].grid(axis="y", alpha=0.25); axes[1].set_axisbelow(True)
    for idx, arr in enumerate(d2):
        axes[1].text(idx + 1, arr.mean(), f"{arr.mean():.3f}", ha="center", va="bottom", fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "gate_weights.png"); plt.close(fig)

    # ---------- readable summary ----------
    lines = ["# Experiment analysis summary (auto-generated)", ""]
    lines.append("## 3-seed averaged validation probabilities (ensemble diagnostic)")
    lines.append("| model | loss | acc | macro F1 | neutral F1 |")
    lines.append("|---|---|---|---|---|")
    for loss in ("ce", "wce"):
        for m in MODEL_ORDER:
            e = ens[f"{m}_{loss}"]
            lines.append(f"| {m} | {loss} | {e['accuracy']:.4f} | {e['macro_f1']:.4f} | {e['per_class']['neutral']['f1']:.4f} |")
    lines += ["", "## Gate stats (gated + WCE, averaged over seeds per sample)", json.dumps(gate_stats, ensure_ascii=False, indent=2),
              "", "## Complementarity (validation, WCE, 3-seed ensemble probabilities)", json.dumps(complement, ensure_ascii=False, indent=2),
              "", "## Bad cases (gated+WCE ensemble val errors)", f"count={len(rows)}; see outputs/bad_cases.csv"]
    (OUT / "analysis_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("ensemble metrics:")
    for loss in ("ce", "wce"):
        for m in MODEL_ORDER:
            e = ens[f"{m}_{loss}"]
            print(f"  {m:>10s} {loss}: acc={e['accuracy']:.4f} macroF1={e['macro_f1']:.4f} neutralF1={e['per_class']['neutral']['f1']:.4f}")
    print("gate stats:", json.dumps(gate_stats, ensure_ascii=False))
    print("complement:", json.dumps(complement, ensure_ascii=False))
    print("figures ->", FIG)


if __name__ == "__main__":
    main()
