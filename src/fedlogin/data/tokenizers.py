"""Dependency-free tokenizers (numpy only), so the data pipeline is testable without torch."""
from __future__ import annotations

import re
import zlib

import numpy as np

PAD, UNK, CLS = 0, 1, 2
_TOKEN_RE = re.compile(r"\[[a-z0-9_]+\]|[a-z0-9_]+")


class CharTokenizer:
    """Printable-ASCII character vocabulary. Non-ASCII maps to UNK. Case is preserved."""

    def __init__(self, max_len: int = 200):
        self.max_len = max_len
        self.chars = [chr(c) for c in range(33, 127)]
        self.index = {ch: i + 3 for i, ch in enumerate(self.chars)}
        self.vocab_size = len(self.chars) + 3

    def encode(self, text: str):
        ids = [CLS] + [self.index.get(ch, UNK) for ch in str(text) if not ch.isspace()]
        ids = ids[: self.max_len]
        n = len(ids)
        return ids + [PAD] * (self.max_len - n), n

    def encode_batch(self, texts):
        return _stack((self.encode(t) for t in texts), len(texts), self.max_len)


class HashTokenizer:
    """Word tokens hashed into a fixed bucket range with crc32 (deterministic across runs)."""

    def __init__(self, vocab_buckets: int = 30000, max_len: int = 256):
        self.max_len = max_len
        self.vocab_size = vocab_buckets

    def _tok_id(self, tok: str) -> int:
        return 3 + zlib.crc32(tok.encode("utf-8")) % (self.vocab_size - 3)

    def encode(self, text: str):
        toks = _TOKEN_RE.findall(str(text).lower())
        ids = [CLS] + [self._tok_id(t) for t in toks]
        ids = ids[: self.max_len]
        n = len(ids)
        return ids + [PAD] * (self.max_len - n), n

    def encode_batch(self, texts):
        return _stack((self.encode(t) for t in texts), len(texts), self.max_len)


def _stack(pairs, count, max_len):
    if count == 0:
        raise ValueError("encode_batch needs at least one text")

    arr = np.zeros((count, max_len), dtype=np.int32)
    lens = np.empty(count, dtype=np.int32)

    for i, (ids, length) in enumerate(pairs):
        arr[i] = ids
        lens[i] = length

    mask = np.arange(max_len)[None, :] < lens[:, None]
    return arr, mask
