"""Dual-branch fusion classifier. Requires torch."""
from __future__ import annotations

import torch
from torch import nn

MODES = ("url_only", "content_only", "fused")


class DualBranchClassifier(nn.Module):
    """URL branch + content branch -> concat -> MLP -> one logit (phishing).

    mode selects the ablation: url_only, content_only or fused. Unused branches are not built.
    """

    def __init__(self, url_enc: nn.Module | None, content_enc: nn.Module | None,
                 mode: str = "fused", hidden: int = 128, dropout: float = 0.1):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.mode = mode
        self.url_enc = url_enc if mode != "content_only" else None
        self.content_enc = content_enc if mode != "url_only" else None
        dim = sum(e.d_model for e in (self.url_enc, self.content_enc) if e is not None)
        if dim == 0:
            raise ValueError("no encoder available for mode " + mode)
        self.head = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(hidden, 1))

    def forward(self, url_ids, url_mask, c_ids, c_mask) -> torch.Tensor:
        parts = []
        if self.url_enc is not None:
            parts.append(self.url_enc(url_ids, url_mask))
        if self.content_enc is not None:
            parts.append(self.content_enc(c_ids, c_mask))
        return self.head(torch.cat(parts, dim=-1)).squeeze(-1)
