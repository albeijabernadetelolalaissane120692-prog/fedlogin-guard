"""Build tokenizers + model from the config. Requires torch."""
from __future__ import annotations

from ..data.tokenizers import CharTokenizer, HashTokenizer
from .encoders import HFEncoder, TransformerSeqEncoder
from .fusion import DualBranchClassifier


def build_tokenizers(cfg):
    m = cfg.model
    if m.url.kind != "char" or m.content.kind != "hash":
        raise NotImplementedError(
            "kind=hf needs the matching HF tokenizer wired in here; the offline path uses "
            "url.kind=char and content.kind=hash.")
    return CharTokenizer(m.url.max_len), HashTokenizer(m.content.vocab_buckets, m.content.max_len)


def build_model(cfg):
    m = cfg.model
    url_tok, c_tok = build_tokenizers(cfg)
    url_enc = TransformerSeqEncoder(url_tok.vocab_size, m.url.d_model, m.url.n_heads,
                                    m.url.n_layers, m.url.max_len, m.dropout)
    c_enc = TransformerSeqEncoder(c_tok.vocab_size, m.content.d_model, m.content.n_heads,
                                  m.content.n_layers, m.content.max_len, m.dropout)
    model = DualBranchClassifier(url_enc, c_enc, m.mode, m.fusion_hidden, m.dropout)
    return model, url_tok, c_tok
