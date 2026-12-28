r"""Offline feature extraction with frozen encoders.

Text   : roberta-base      -> [CLS] vector (768) + masked-mean vector (768) = 1536-d
Image  : openai/clip-vit-base-patch16 vision tower
         -> projected image embedding (512) + pooler output (768) = 1280-d

Features are cached as .npz so all fusion heads / ablations / seeds share the
exact same encoder outputs; this is what keeps the head comparison controlled.

Run from project root (PowerShell):
    D:\ml-env\lab5\Scripts\python.exe -m src.features --modality text --model roberta-base --out cache/text_roberta-base.npz
    D:\ml-env\lab5\Scripts\python.exe -m src.features --modality image --model openai/clip-vit-base-patch16 --out cache/image_clip-b16.npz
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .data_utils import DATA_DIR, ROOT, load_labeled_split, read_texts, save_json


def pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def extract_text(model_id: str, ids: list[int], out_path: Path, device: torch.device,
                 batch_size: int, max_length: int, max_samples: int | None) -> None:
    from transformers import AutoModel, AutoTokenizer

    ids = ids[:max_samples] if max_samples else ids
    texts = read_texts(ids)
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id).eval().to(device)
    n_params = sum(p.numel() for p in model.parameters())

    feats: list[np.ndarray] = []
    t0 = time.time()
    with torch.inference_mode():
        for start in range(0, len(ids), batch_size):
            batch_ids = ids[start:start + batch_size]
            batch_texts = [texts[g] for g in batch_ids]
            enc = tok(batch_texts, padding=True, truncation=True, max_length=max_length,
                      return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            if device.type == "cuda":
                with torch.autocast("cuda", dtype=torch.float16):
                    out = model(**enc)
            else:
                out = model(**enc)
            hidden = out.last_hidden_state.float()              # [B, T, 768]
            mask = enc["attention_mask"].unsqueeze(-1).float()
            mean = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            cls = hidden[:, 0]
            feats.append(torch.cat([cls, mean], dim=1).cpu().numpy())
            if start == 0 or (start // batch_size) % 10 == 0:
                print(f"[text] {start + len(batch_ids)}/{len(ids)}  {time.time() - t0:.1f}s", flush=True)
    f = np.concatenate(feats, axis=0).astype(np.float32)
    assert f.shape[0] == len(ids)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, ids=np.array(ids, dtype=np.int64), features=f)
    meta = {"modality": "text", "model_id": model_id, "feature_dim": int(f.shape[1]),
            "pooling": "concat([CLS], masked_mean)", "max_length": max_length,
            "n_samples": len(ids), "model_params": int(n_params),
            "dtype": "float32", "device": str(device), "seconds": round(time.time() - t0, 1),
            "torch": torch.__version__}
    save_json(meta, out_path.with_suffix(".json"))
    print(f"[ok] text features {f.shape} -> {out_path} ({meta['seconds']}s)", flush=True)


def extract_image(model_id: str, ids: list[int], out_path: Path, device: torch.device,
                  batch_size: int, max_samples: int | None) -> None:
    from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

    ids = ids[:max_samples] if max_samples else ids
    processor = CLIPImageProcessor.from_pretrained(model_id)
    model = CLIPVisionModelWithProjection.from_pretrained(model_id).eval().to(device)
    n_params = sum(p.numel() for p in model.parameters())

    feats: list[np.ndarray] = []
    t0 = time.time()
    with torch.inference_mode():
        for start in range(0, len(ids), batch_size):
            batch_ids = ids[start:start + batch_size]
            images = []
            for g in batch_ids:
                with Image.open(DATA_DIR / f"{g}.jpg") as im:
                    images.append(im.convert("RGB"))
            pixel = processor(images=images, return_tensors="pt")["pixel_values"].to(device)
            if device.type == "cuda":
                with torch.autocast("cuda", dtype=torch.float16):
                    out = model(pixel_values=pixel)
            else:
                out = model(pixel_values=pixel)
            emb = out.image_embeds.float()      # [B, 512] projected CLIP space
            # transformers >=5 returns image_embeds + last_hidden_state only;
            # the CLS token is the first position of last_hidden_state.
            pooled = out.last_hidden_state[:, 0, :].float()  # [B, 768]
            feats.append(torch.cat([emb, pooled], dim=1).cpu().numpy())
            if start == 0 or (start // batch_size) % 10 == 0:
                print(f"[image] {start + len(batch_ids)}/{len(ids)}  {time.time() - t0:.1f}s", flush=True)
    f = np.concatenate(feats, axis=0).astype(np.float32)
    assert f.shape[0] == len(ids)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, ids=np.array(ids, dtype=np.int64), features=f)
    meta = {"modality": "image", "model_id": model_id, "feature_dim": int(f.shape[1]),
            "pooling": "concat([image_embeds 512], [CLS last_hidden_state 768])",
            "preprocess": "CLIPImageProcessor (224x224 center crop)",
            "n_samples": len(ids), "model_params": int(n_params),
            "dtype": "float32", "device": str(device), "seconds": round(time.time() - t0, 1),
            "torch": torch.__version__}
    save_json(meta, out_path.with_suffix(".json"))
    print(f"[ok] image features {f.shape} -> {out_path} ({meta['seconds']}s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modality", choices=["text", "image"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-length", type=int, default=160)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out_path = Path(args.out)
    if out_path.is_absolute():
        out_path = out_path
    else:
        out_path = ROOT / out_path
    if out_path.exists() and not args.force:
        print(f"[skip] {out_path} exists (use --force to recompute)")
        return

    train_ids, test_ids, _, _, _ = load_labeled_split()
    ids = sorted(set(train_ids) | set(test_ids))
    device = pick_device(args.device)
    print(f"device={device} model={args.model} ids={len(ids)}", flush=True)
    if args.modality == "text":
        extract_text(args.model, ids, out_path, device, args.batch_size, args.max_length, args.max_samples)
    else:
        extract_image(args.model, ids, out_path, device, args.batch_size, args.max_samples)


if __name__ == "__main__":
    main()
