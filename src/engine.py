"""Training / evaluation engine for the frozen-feature fusion heads."""
from __future__ import annotations

import copy
import random
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .data_utils import LABELS, ROOT
from .models import MODEL_TYPES, build_model, count_parameters


@dataclass
class HeadConfig:
    d: int = 256
    hidden: int = 256
    dropout: float = 0.25
    lr: float = 1e-3
    weight_decay: float = 1e-2
    epochs: int = 60
    batch_size: int = 128
    grad_clip: float = 1.0
    scheduler: str = "cosine"
    eta_min_ratio: float = 0.05


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_feature_matrix(text_path: Path, image_path: Path):
    """Return ids (list[int]), X_text [N,1536], X_image [N,1280] aligned by guid."""
    t = np.load(text_path)
    im = np.load(image_path)
    tids = t["ids"].astype(np.int64)
    iids = im["ids"].astype(np.int64)
    common = sorted(set(tids.tolist()) & set(iids.tolist()))
    tmap = {int(g): k for k, g in enumerate(tids.tolist())}
    imap = {int(g): k for k, g in enumerate(iids.tolist())}
    xt = t["features"][[tmap[g] for g in common]].astype(np.float32)
    xi = im["features"][[imap[g] for g in common]].astype(np.float32)
    assert xt.shape[0] == xi.shape[0] == len(common)
    assert xt.shape[1] == 1536, xt.shape
    assert xi.shape[1] == 1280, xi.shape
    return common, torch.from_numpy(xt), torch.from_numpy(xi)


def class_weights(y: np.ndarray) -> np.ndarray:
    """Normalized inverse-frequency weights, mean 1, computed on training rows only."""
    counts = np.bincount(y, minlength=len(LABELS)).astype(np.float64)
    w = len(y) / (len(LABELS) * counts)
    w = w / w.mean()
    return w.astype(np.float32)


def compute_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict:
    from sklearn.metrics import accuracy_score, f1_score, log_loss, precision_recall_fscore_support, confusion_matrix

    y_true = np.asarray(y_true).astype(int)
    probs = np.asarray(probs, dtype=np.float64)
    probs = probs / probs.sum(axis=1, keepdims=True)
    pred = probs.argmax(axis=1)
    p, r, f1, sup = precision_recall_fscore_support(y_true, pred, labels=[0, 1, 2], zero_division=0)
    cm = confusion_matrix(y_true, pred, labels=[0, 1, 2])
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "macro_f1": float(f1_score(y_true, pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, pred, average="weighted", zero_division=0)),
        "log_loss": float(log_loss(y_true, np.clip(probs, 1e-9, 1.0), labels=[0, 1, 2])),
        "per_class": {
            LABELS[i]: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f1[i]), "support": int(sup[i])}
            for i in range(3)
        },
        "confusion_matrix": cm.tolist(),
        "pred_counts": {LABELS[i]: int((pred == i).sum()) for i in range(3)},
    }


def _forward_logits(model, x_t, x_i, model_type):
    logits, gate = model(x_t, x_i)
    return logits, gate


@torch.inference_mode()
def predict_probs(model, x_t, x_i, device, batch_size=512):
    model.eval()
    outs, gates = [], []
    for s in range(0, x_t.shape[0], batch_size):
        logits, gate = _forward_logits(model, x_t[s:s + batch_size], x_i[s:s + batch_size], None)
        outs.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
        if gate is not None:
            gates.append(gate.float().cpu().numpy())
    probs = np.concatenate(outs, axis=0)
    gate_arr = np.concatenate(gates, axis=0) if gates else None
    return probs, gate_arr


def train_head(
    model_type: str,
    loss_type: str,
    seed: int,
    x_t_tr, x_i_tr, y_tr,
    x_t_va, x_i_va, y_va,
    cfg: HeadConfig,
    device: torch.device,
    epochs: int | None = None,
    selection: bool = True,
):
    """Train one head on frozen features.

    selection=True  : evaluate every epoch and keep the checkpoint with best
                      validation macro-F1 (ties: earlier epoch).
    selection=False : just train for `epochs` and return final probabilities.

    Returns dict with `metrics`, `probs_val`, `gates_val`, `best_epoch`,
    `history`, `state_dict`, `model_config`.
    """
    set_seed(seed)
    train_epochs = int(epochs if epochs is not None else cfg.epochs)
    model = build_model(model_type, int(x_t_tr.shape[1]), int(x_i_tr.shape[1]),
                        d=cfg.d, hidden=cfg.hidden, dropout=cfg.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    if cfg.scheduler == "cosine":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs,
                                                           eta_min=cfg.lr * cfg.eta_min_ratio)
    else:
        sched = None

    y_tr_t = torch.as_tensor(y_tr, dtype=torch.long, device=device)
    y_va_np = np.asarray(y_va).astype(int)
    if loss_type == "wce":
        w = class_weights(np.asarray(y_tr))
        criterion = nn.CrossEntropyLoss(weight=torch.as_tensor(w, device=device))
    elif loss_type == "ce":
        criterion = nn.CrossEntropyLoss()
    else:
        raise ValueError(loss_type)

    x_t_tr_d, x_i_tr_d = x_t_tr.to(device), x_i_tr.to(device)
    x_t_va_d, x_i_va_d = x_t_va.to(device), x_i_va.to(device)
    n_tr = x_t_tr.shape[0]
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)

    best = None
    history = []
    t0 = time.time()
    for epoch in range(1, train_epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, generator=g)
        total_loss = 0.0
        for s in range(0, n_tr, cfg.batch_size):
            idx = perm[s:s + cfg.batch_size].to(device)
            opt.zero_grad(set_to_none=True)
            logits, _ = _forward_logits(model, x_t_tr_d[idx], x_i_tr_d[idx], model_type)
            loss = criterion(logits, y_tr_t[idx])
            loss.backward()
            if cfg.grad_clip and cfg.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            total_loss += float(loss.item()) * len(idx)
        if sched is not None:
            sched.step()
        avg_loss = total_loss / n_tr

        if selection:
            probs, gates = predict_probs(model, x_t_va_d, x_i_va_d, device)
            metrics = compute_metrics(y_va_np, probs)
            history.append({"epoch": epoch, "train_loss": round(avg_loss, 6),
                            "val_accuracy": round(metrics["accuracy"], 6),
                            "val_macro_f1": round(metrics["macro_f1"], 6)})
            if best is None or metrics["macro_f1"] > best["metrics"]["macro_f1"]:
                best = {
                    "metrics": metrics,
                    "probs_val": probs,
                    "gates_val": gates,
                    "best_epoch": epoch,
                    "model_config": {"model_type": model_type, "text_dim": int(x_t_tr.shape[1]),
                                     "image_dim": int(x_i_tr.shape[1]), "d": cfg.d,
                                     "hidden": cfg.hidden, "dropout": cfg.dropout},
                }
                # keep a checkpoint of best weights so far (small CPU-side copy)
                best["state_dict"] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            history.append({"epoch": epoch, "train_loss": round(avg_loss, 6)})

    if selection:
        metrics = best["metrics"]
        probs = best["probs_val"]
        gates = best["gates_val"]
        best_epoch = best["best_epoch"]
        state = best["state_dict"]
    else:
        probs, gates = predict_probs(model, x_t_va_d, x_i_va_d, device)
        metrics = compute_metrics(y_va_np, probs)
        best_epoch = train_epochs
        state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        history.append({"epoch": "final", "val_accuracy": round(metrics["accuracy"], 6),
                        "val_macro_f1": round(metrics["macro_f1"], 6)})

    return {
        "metrics": metrics,
        "probs_val": probs,
        "gates_val": gates,
        "best_epoch": int(best_epoch),
        "history": history,
        "state_dict": state,
        "model_config": {"model_type": model_type, "text_dim": int(x_t_tr.shape[1]),
                         "image_dim": int(x_i_tr.shape[1]), "d": cfg.d, "hidden": cfg.hidden,
                         "dropout": cfg.dropout},
        "n_params": int(count_parameters(model)),
        "seconds": round(time.time() - t0, 2),
        "final_train_loss": float(avg_loss),
    }
