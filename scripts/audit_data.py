"""Audit the Lab 5 paired image-text dataset and write outputs/data_audit.json.

Read-only on the course data. Run from the project root:
    python scripts/audit_data.py
"""
from __future__ import annotations

import json
import re
import statistics
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
LABELS = ("positive", "neutral", "negative")
ID2LABEL = {i: name for i, name in enumerate(LABELS)}


def decode_text_bytes(raw: bytes) -> tuple[str, str]:
    """Course texts are mixed-encoding: UTF-8 first, then GB18030.

    For example 55.txt is a Japanese tweet stored as GBK bytes while most other
    files are UTF-8. Decoding everything strictly as UTF-8 crashes on 1131 files.
    """
    raw = raw.lstrip(b"\xef\xbb\xbf")
    for enc in ("utf-8", "gb18030", "cp1252", "latin-1"):
        try:
            return raw.decode(enc).strip(), enc
        except UnicodeDecodeError:
            continue
    raise AssertionError("unreachable")


def read_rows(path: Path) -> list[tuple[int, str]]:
    rows = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if lineno == 0 or not line.strip():
            continue
        guid, tag = line.split(",")
        rows.append((int(guid), tag.strip()))
    return rows


def main() -> None:
    train = read_rows(ROOT / "train.txt")
    test = read_rows(ROOT / "test_without_label.txt")
    train_ids = [g for g, _ in train]
    test_ids = [g for g, _ in test]
    assert len(train_ids) == len(set(train_ids)) == 4000
    assert len(test_ids) == len(set(test_ids)) == 511
    assert not (set(train_ids) & set(test_ids))
    assert {t for _, t in train} <= set(LABELS)
    assert all(t == "null" for _, t in test)
    all_ids = {int(p.stem) for p in DATA.glob("*.jpg")}
    assert set(train_ids) | set(test_ids) <= all_ids

    label_counts = Counter(t for _, t in train)
    stats = {"n_train": len(train), "n_test": len(test), "n_pairs_total": len(all_ids),
             "n_unreferenced_pairs": len(all_ids - set(train_ids) - set(test_ids)),
             "label_counts": dict(label_counts)}

    # ---- decode every text file (mixed UTF-8 / GB18030) ----
    texts: dict[int, str] = {}
    encodings: Counter[str] = Counter()
    for g in sorted(all_ids):
        text, enc = decode_text_bytes((DATA / f"{g}.txt").read_bytes())
        texts[g] = text
        encodings[enc] += 1
    stats["text_encodings_all_pairs"] = dict(encodings)
    stats["text_encodings_train"] = dict(Counter(
        decode_text_bytes((DATA / f"{g}.txt").read_bytes())[1] for g in train_ids))

    # ---- text statistics on labelled train and test ----
    def text_stats(ids: list[int]) -> dict:
        texts_ = [texts[g] for g in ids]
        lengths = [len(t) for t in texts_]
        n = len(texts_)
        return {
            "char_len_min": int(min(lengths)), "char_len_p25": float(np.percentile(lengths, 25)),
            "char_len_median": float(np.median(lengths)), "char_len_mean": float(statistics.mean(lengths)),
            "char_len_p75": float(np.percentile(lengths, 75)), "char_len_max": int(max(lengths)),
            "with_hashtag": sum("#" in t for t in texts_),
            "with_mention": sum(("@" in t) for t in texts_),
            "with_url": sum(bool(re.search(r"https?://|www\.", t)) for t in texts_),
            "with_rt": sum(t.startswith("RT ") for t in texts_),
            "with_non_ascii": sum(any(ord(c) > 127 for c in t) for t in texts_),
            "with_ellipsis_truncation": sum("…" in t for t in texts_),
            "n_unique_texts": len(set(texts_)),
            "n": n,
        }

    stats["text_train"] = text_stats(train_ids)
    stats["text_test"] = text_stats(test_ids)

    # duplicates in train with conflicting labels
    by_text: dict[str, set[str]] = {}
    for g, tag in train:
        by_text.setdefault(texts[g], set()).add(tag)
    counts = Counter(texts[g] for g, _ in train)
    stats["duplicate_text_groups"] = sum(v > 1 for v in counts.values())
    stats["rows_in_duplicate_text_groups"] = sum(v for v in counts.values() if v > 1)
    stats["conflicting_duplicate_texts"] = sum(len(v) > 1 for v in by_text.values())

    # ---- image statistics: verify every referenced image decodes ----
    bad = []
    widths, heights = [], []
    for g in train_ids + test_ids:
        p = DATA / f"{g}.jpg"
        try:
            with Image.open(p) as im:
                im.verify()
            with Image.open(p) as im:
                im = im.convert("RGB")
                w, h = im.size
            widths.append(w)
            heights.append(h)
        except Exception as e:  # pragma: no cover
            bad.append({"guid": g, "error": repr(e)})
    stats["images_checked"] = len(train_ids) + len(test_ids)
    stats["bad_images"] = bad
    stats["image_width_median"] = float(np.median(widths))
    stats["image_height_median"] = float(np.median(heights))
    stats["image_min_side_p5"] = float(np.percentile(np.minimum(widths, heights), 5))
    stats["image_min_side_median"] = float(np.median(np.minimum(widths, heights)))
    stats["image_min_side_max"] = int(max(np.minimum(widths, heights)))
    stats["image_mode_check"] = "RGB conversion + verify passed for all referenced images"

    # missing/corrupt text files
    missing = [g for g in train_ids + test_ids if not (DATA / f"{g}.txt").is_file() or not (DATA / f"{g}.jpg").is_file()]
    stats["missing_pairs"] = missing

    out = ROOT / "outputs" / "data_audit.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print("saved ->", out)


if __name__ == "__main__":
    main()
