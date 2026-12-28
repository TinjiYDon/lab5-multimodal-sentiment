"""Download the frozen encoders used by Lab 5.

Usage (China mirror is optional):
    set HF_ENDPOINT=https://hf-mirror.com
    python scripts/download_models.py

Models:
    * roberta-base                  text encoder (125M parameters)
    * openai/clip-vit-base-patch16  image encoder (ViT-B/16 vision tower)
"""
from __future__ import annotations

import argparse
import os
import time

from huggingface_hub import snapshot_download

ROBERTA_PATTERNS = [
    "config.json",
    "model.safetensors",
    "vocab.json",
    "merges.txt",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
]
CLIP_PATTERNS = [
    "config.json",
    "preprocessor_config.json",
    "model.safetensors",
    "pytorch_model.bin",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--text-model", default="roberta-base")
    ap.add_argument("--image-model", default="openai/clip-vit-base-patch16")
    ap.add_argument("--cache-dir", default=None, help="override Hugging Face cache dir")
    args = ap.parse_args()

    for repo, patterns in ((args.text_model, ROBERTA_PATTERNS), (args.image_model, CLIP_PATTERNS)):
        t0 = time.time()
        path = snapshot_download(repo_id=repo, allow_patterns=patterns, cache_dir=args.cache_dir)
        print(f"[ok] {repo} -> {path} ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
