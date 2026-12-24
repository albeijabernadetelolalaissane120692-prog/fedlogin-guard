"""Transformer encoders. Requires torch."""
from __future__ import annotations

import torch
from torch import nn


class TransformerSeqEncoder(nn.Module):
    """Token ids -> one vector (CLS pooling). Pre-norm encoder trained from scratch."""

    def __init__(self, vocab_size: int, d_model: int = 128, n_heads: int = 4, n_layers: int = 3,
                 max_len: int = 200, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.tok = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, dim_feedforward=4 * d_model,
                                           dropout=dropout, batch_first=True, norm_first=True,
                                           activation="gelu")
        self.enc = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """ids [B,L] long; mask [B,L] bool, True = real token. Position 0 is CLS."""
        pos = torch.arange(ids.size(1), device=ids.device)[None, :]
        x = self.tok(ids) + self.pos(pos)
        x = self.enc(x, src_key_padding_mask=~mask)
        return self.norm(x[:, 0])


class HFEncoder(nn.Module):
    """Optional pretrained encoder (e.g. a small BERT-family checkpoint) -> pooled CLS vector.

    Needs `transformers` and a downloaded checkpoint, so it is opt-in via model.*.kind = hf.
    """

    def __init__(self, name: str, out_dim: int):
        super().__init__()
        from transformers import AutoModel  # imported lazily
        self.m = AutoModel.from_pretrained(name)
        self.proj = nn.Linear(self.m.config.hidden_size, out_dim)
        self.d_model = out_dim

    def forward(self, ids, mask):
        h = self.m(input_ids=ids, attention_mask=mask.long()).last_hidden_state[:, 0]
        return self.proj(h)
