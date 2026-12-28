"""Shared data utilities for Lab 5 (multimodal sentiment analysis).

Course data are mixed-encoding social-media posts. 1,131 / 4,869 text files are
not valid UTF-8 (mostly GB18030). Always go through decode_text_bytes().
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
LABELS = ("positive", "neutral", "negative")
LABEL2ID = {name: i for i, name in enumerate(LABELS)}
ID2LABEL = {i: name for i, name in enumerate(LABELS)}


def decode_text_bytes(raw: bytes) -> tuple[str, str]:
    """Decode one course text file; returns (text, encoding_name).

    Try strict UTF-8 first, then GB18030 (superset of GBK/CP936), then the two
    legacy single-byte western encodings as a last resort. We never silently
    replace bytes with U+FFFD.
    """
    raw = raw.lstrip(b"\xef\xbb\xbf")
    for enc in ("utf-8", "gb18030", "cp1252", "latin-1"):
        try:
            return raw.decode(enc).strip(), enc
        except UnicodeDecodeError:
            continue
    raise AssertionError("unreachable")


def read_texts(ids: Iterable[int]) -> dict[int, str]:
    out: dict[int, str] = {}
    for g in ids:
        out[int(g)] = decode_text_bytes((DATA_DIR / f"{int(g)}.txt").read_bytes())[0]
    return out


def read_text_with_encoding(g: int) -> tuple[str, str]:
    return decode_text_bytes((DATA_DIR / f"{g}.txt").read_bytes())


def read_rows(path: Path) -> list[tuple[int, str]]:
    rows: list[tuple[int, str]] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if lineno == 0 or not line.strip():
            continue
        guid, tag = line.split(",")
        rows.append((int(guid), tag.strip()))
    return rows


def load_labeled_split() -> tuple[list[int], list[int], list[int], list[str], list[str]]:
    train_rows = read_rows(ROOT / "train.txt")
    test_rows = read_rows(ROOT / "test_without_label.txt")
    train_ids = [g for g, _ in train_rows]
    train_tags = [t for _, t in train_rows]
    test_ids = [g for g, _ in test_rows]
    test_tags = [t for _, t in test_rows]
    assert len(train_ids) == len(set(train_ids)) == 4000
    assert len(test_ids) == len(set(test_ids)) == 511
    assert not (set(train_ids) & set(test_ids))
    assert all(t == "null" for t in test_tags)
    return train_ids, test_ids, [LABEL2ID[t] for t in train_tags], train_tags, test_tags


def make_validation_split(
    train_ids: list[int],
    y: np.ndarray,
    texts: dict[int, str],
    seed: int = 42,
    n_splits: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Group-aware stratified 80/20 split.

    Exact duplicate texts are kept in one group so the same tweet cannot appear
    in both train and validation (there are 122 duplicate groups, 34 with
    conflicting labels). Returns arrays of row indices into train_ids.
    """
    from sklearn.model_selection import StratifiedGroupKFold

    import re

    def norm_key(t: str) -> str:
        return re.sub(r"\s+", " ", t.strip().lower())

    groups = np.array([norm_key(texts[g]) for g in train_ids])
    y = np.asarray(y)
    candidates = []
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for k, (tr, va) in enumerate(sgkf.split(np.zeros(len(y)), y, groups=groups)):
        # score: closeness of val size to 20% and class proportions to full train
        size_err = abs(len(va) / len(y) - 1.0 / n_splits)
        full_p = np.bincount(y, minlength=3) / len(y)
        va_p = np.bincount(y[va], minlength=3) / len(va)
        dist_err = float(np.abs(full_p - va_p).sum())
        candidates.append((size_err + dist_err, k, tr, va))
    _, best_k, tr, va = sorted(candidates, key=lambda x: (x[0], x[1]))[0]
    return tr.astype(np.int64), va.astype(np.int64)


def save_json(obj, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
