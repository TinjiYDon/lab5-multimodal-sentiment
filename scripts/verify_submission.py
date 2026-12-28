"""Pre-submission checks for Lab 5 artifacts.

Usage:
    python scripts/verify_submission.py
    python scripts/verify_submission.py --zip ../提交_10245501470/10245501470_唐竟涵_实验五.zip
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALLOWED = {"positive", "neutral", "negative"}
LABEL_ORDER = ["positive", "neutral", "negative"]


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)
    print("[ok]", msg)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default=None)
    args = ap.parse_args()

    # 1) test predictions in submission format
    orig_path = ROOT / "test_without_label.txt"
    pred_path = ROOT / "outputs" / "test_predictions.txt"
    check(pred_path.exists(), "outputs/test_predictions.txt exists")
    if orig_path.exists():
        orig = orig_path.read_text(encoding="utf-8").splitlines()
        pred = pred_path.read_text(encoding="utf-8").splitlines()
        check(len(orig) == len(pred) == 512, "511 samples + header")
        check(orig[0].strip() == pred[0].strip() == "guid,tag", "header is guid,tag")
        orig_ids = [line.split(",")[0].strip() for line in orig[1:] if line.strip()]
        pred_rows = [line.strip().split(",") for line in pred[1:] if line.strip()]
        pred_ids = [r[0] for r in pred_rows]
        check(orig_ids == pred_ids, "guid order identical to test_without_label.txt")
        check(len(set(pred_ids)) == 511, "511 unique guids")
        check(all(len(r) == 2 and r[1] in ALLOWED for r in pred_rows), "every tag in {positive,neutral,negative}")
        counts = Counter(r[1] for r in pred_rows)
        print("     prediction counts:", dict(counts))
    else:
        print("[warn] test_without_label.txt not present; only format checks on prediction file")
        pred = pred_path.read_text(encoding="utf-8").splitlines()
        check(len(pred) == 512, "511 samples + header")
        check(all(len(l.split(",")) == 2 and l.split(",")[1] in ALLOWED for l in pred[1:]), "valid tags")

    # 2) probability table consistency
    prob_path = ROOT / "outputs" / "test_probabilities.csv"
    check(prob_path.exists(), "outputs/test_probabilities.csv exists")
    with prob_path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    check(len(rows) == 511, "probability table has 511 rows")
    for r in rows:
        s = sum(float(r[f"prob_{c}"]) for c in LABEL_ORDER)
        if abs(s - 1.0) > 1e-4:
            raise AssertionError(f"probabilities do not sum to 1 for guid {r['guid']}: {s}")
        best = max(LABEL_ORDER, key=lambda c: float(r[f"prob_{c}"]))
        if best != r["predicted_tag"]:
            raise AssertionError(f"argmax mismatch for guid {r['guid']}")
    check(True, "all probability rows sum to 1 and argmax matches predicted_tag")
    if orig_path.exists():
        check([r["guid"] for r in rows] == orig_ids, "probability table guid order matches")

    # 3) experiment outputs
    for rel in ["outputs/results_summary.csv", "outputs/results_summary.json", "outputs/runs_raw.csv",
                "outputs/analysis_summary.json", "outputs/best_config.json",
                "outputs/figures/model_comparison.png", "outputs/figures/confusion_matrix.png",
                "outputs/figures/gate_weights.png", "outputs/split_info.json",
                "README.md", "requirements.txt"]:
        check((ROOT / rel).exists(), f"{rel} exists")
    summary = json.loads((ROOT / "outputs/results_summary.json").read_text(encoding="utf-8"))
    check(len(summary["summary"]) == 10, "10 summary rows (5 models x 2 losses)")
    for row in summary["summary"]:
        for k in ("accuracy_mean", "macro_f1_mean", "macro_f1_std"):
            assert isinstance(row[k], (int, float))
    runs = list((ROOT / "outputs" / "runs").glob("*.json"))
    check(len(runs) == 30, "30 run JSON files (5 models x 2 losses x 3 seeds)")

    # 4) optional zip checks
    if args.zip:
        zpath = Path(args.zip).resolve()
        check(zpath.exists(), f"zip exists: {zpath}")
        with zipfile.ZipFile(zpath) as z:
            names = [n.replace("\\", "/") for n in z.namelist()]
            bad = [n for n in names if "/data/" in n or n.endswith("/train.txt") or n.endswith("/test_without_label.txt")
                   or n in ("data/", "train.txt", "test_without_label.txt")]
            check(not bad, f"zip contains no raw data files (found {bad[:3]})")
            check(any(n.endswith("README.md") for n in names), "zip contains README.md")
            check(any(n.endswith("requirements.txt") for n in names), "zip contains requirements.txt")
            check(any(n.endswith("test_predictions.txt") for n in names), "zip contains test_predictions.txt")
            check(any(n.lower().endswith(".pdf") for n in names), "zip contains report PDF")
            check(not any("__pycache__" in n for n in names), "zip has no __pycache__")
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
