"""Build the single compact summary figure that replaces the template's figure box.

The template's figure placeholder row has an exact height of about 1.66 inch.
We therefore make a wide, short two-panel figure (aspect ratio 5.5:1.6) and
insert it at 5.5 inch width so the template row height does not need changing.
"""
from __future__ import annotations

from pathlib import Path

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "figures" / "report_summary.png"


def main() -> None:
    summary = json.loads((ROOT / "outputs" / "results_summary.json").read_text(encoding="utf-8"))
    analysis = json.loads((ROOT / "outputs" / "analysis_summary.json").read_text(encoding="utf-8"))
    models = ["text_only", "image_only", "late_avg", "concat", "gated"]
    labels = ["Text only", "Image only", "Late avg", "Concat", "Gated (ours)"]
    rows = summary["summary"]

    fig = plt.figure(figsize=(11.0, 3.2), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[2.55, 1.0], wspace=0.24,
                          left=0.065, right=0.985, top=0.80, bottom=0.21)
    ax = fig.add_subplot(gs[0, 0])
    x = np.arange(len(models)); w = 0.36
    for j, (loss, color, name) in enumerate((("ce", "#8fb8de", "CE"), ("wce", "#e07a5f", "Weighted CE"))):
        means = [next(r["macro_f1_mean"] for r in rows if r["model_type"] == m and r["loss"] == loss) for m in models]
        stds = [next(r["macro_f1_std"] for r in rows if r["model_type"] == m and r["loss"] == loss) for m in models]
        ax.bar(x + (j - 0.5) * w, means, w, yerr=stds, capsize=2.5, color=color, label=name,
               error_kw={"elinewidth": 1.0, "ecolor": "#333333"})
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=14)
    ax.set_ylabel("Validation Macro-F1", fontsize=15)
    ax.tick_params(axis="y", labelsize=12)
    ax.set_ylim(0.55, 0.68)
    ax.grid(axis="y", alpha=0.25); ax.set_axisbelow(True)
    ax.legend(fontsize=13, frameon=False, loc="upper left", ncol=2)
    ax.set_title("(a) Validation Macro-F1, mean ± std over 3 seeds", fontsize=16, loc="left")

    ax2 = fig.add_subplot(gs[0, 1])
    cm = np.array(analysis["ensemble_val_metrics"]["gated_wce"]["confusion_matrix"])
    im = ax2.imshow(cm, cmap="Blues")
    for i in range(3):
        for j in range(3):
            ax2.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=16,
                     color="white" if cm[i, j] > cm.max() * 0.55 else "black")
    ax2.set_xticks(range(3)); ax2.set_yticks(range(3))
    ax2.set_xticklabels(["Pos", "Neu", "Neg"], fontsize=13)
    ax2.set_yticklabels(["Pos", "Neu", "Neg"], fontsize=13)
    ax2.set_xlabel("Predicted", fontsize=13)
    ax2.set_ylabel("True", fontsize=13)
    ax2.set_title("(b) Gated + WCE (val)", fontsize=13.5, loc="left")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=300)
    plt.close(fig)
    print("saved", OUT)


if __name__ == "__main__":
    main()
