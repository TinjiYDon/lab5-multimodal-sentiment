"""Fusion heads trained on frozen text/image features.

All fusion variants share the same modality projectors and comparable hidden
widths. Only the way the two projected modalities are combined changes.
"""
from __future__ import annotations

import torch
from torch import nn


class Projector(nn.Module):
    def __init__(self, in_dim: int, d: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _head(d_in: int, hidden: int, dropout: float, n_classes: int = 3) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(d_in, hidden),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(hidden, n_classes),
    )


class TextOnly(nn.Module):
    def __init__(self, text_dim, image_dim, d, hidden, dropout):
        super().__init__()
        self.proj_t = Projector(text_dim, d, dropout)
        self.head = _head(d, hidden, dropout)

    def forward(self, h_t, h_i):
        return self.head(self.proj_t(h_t)), None


class ImageOnly(nn.Module):
    def __init__(self, text_dim, image_dim, d, hidden, dropout):
        super().__init__()
        self.proj_i = Projector(image_dim, d, dropout)
        self.head = _head(d, hidden, dropout)

    def forward(self, h_t, h_i):
        return self.head(self.proj_i(h_i)), None


class ConcatFusion(nn.Module):
    """Feature-level (early) fusion: concatenate projected vectors."""

    def __init__(self, text_dim, image_dim, d, hidden, dropout):
        super().__init__()
        self.proj_t = Projector(text_dim, d, dropout)
        self.proj_i = Projector(image_dim, d, dropout)
        self.head = _head(2 * d, hidden, dropout)

    def forward(self, h_t, h_i):
        z = torch.cat([self.proj_t(h_t), self.proj_i(h_i)], dim=-1)
        return self.head(z), None


class LateAverage(nn.Module):
    """Decision-level (late) fusion: average of two unimodal logit heads."""

    def __init__(self, text_dim, image_dim, d, hidden, dropout):
        super().__init__()
        self.proj_t = Projector(text_dim, d, dropout)
        self.proj_i = Projector(image_dim, d, dropout)
        self.head_t = _head(d, hidden, dropout)
        self.head_i = _head(d, hidden, dropout)

    def forward(self, h_t, h_i):
        logits = 0.5 * (self.head_t(self.proj_t(h_t)) + self.head_i(self.proj_i(h_i)))
        return logits, None


class GatedFusion(nn.Module):
    """Ours: sample-adaptive sigmoid gates with a gated concatenation.

    g_t, g_i = sigmoid(W_g [z_t ; z_i])          (independent gates, R^2)
    z_fused  = [g_t * z_t ; g_i * z_i]
    logits   = head(z_fused)

    Design notes (evidence-driven):
    * A first version used g = softmax(MLP(...)) and summed g_t*z_t + g_i*z_i.
      It under-fit/over-regularised (val macro-F1 ~0.60) and lost the
      complementary signal that makes concatenation strong.
    * Keeping both gated vectors (concatenation) and using a linear sigmoid
      gate gives the classifier an unconstrained view while still letting the
      gate down-weight an unreliable modality per sample.  It reaches parity
      with plain concatenation in our validation experiments; see README for
      the honest comparison (no significant gain over concat).
    """

    def __init__(self, text_dim, image_dim, d, hidden, dropout):
        super().__init__()
        self.proj_t = Projector(text_dim, d, dropout)
        self.proj_i = Projector(image_dim, d, dropout)
        self.gate = nn.Linear(2 * d, 2)
        self.head = _head(2 * d, hidden, dropout)

    def forward(self, h_t, h_i, return_gate: bool = False):
        z_t = self.proj_t(h_t)
        z_i = self.proj_i(h_i)
        g = torch.sigmoid(self.gate(torch.cat([z_t, z_i], dim=-1)))
        fused = torch.cat([g[:, 0:1] * z_t, g[:, 1:2] * z_i], dim=-1)
        logits = self.head(fused)
        if return_gate:
            return logits, g
        return logits, g


MODEL_TYPES = ("text_only", "image_only", "concat", "late_avg", "gated")


def build_model(model_type: str, text_dim: int = 1536, image_dim: int = 1280,
                d: int = 256, hidden: int = 256, dropout: float = 0.25) -> nn.Module:
    if model_type == "text_only":
        return TextOnly(text_dim, image_dim, d, hidden, dropout)
    if model_type == "image_only":
        return ImageOnly(text_dim, image_dim, d, hidden, dropout)
    if model_type == "concat":
        return ConcatFusion(text_dim, image_dim, d, hidden, dropout)
    if model_type == "late_avg":
        return LateAverage(text_dim, image_dim, d, hidden, dropout)
    if model_type == "gated":
        return GatedFusion(text_dim, image_dim, d, hidden, dropout)
    raise ValueError(f"unknown model_type: {model_type}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
