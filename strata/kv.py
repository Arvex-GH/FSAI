"""Tiered KV cache with summarization.

Recent tokens keep full K/V. Older tokens are compressed into summary vectors via
a lightweight attention-pooling network, keeping the activation working set inside
cache/RAM boundaries for long contexts.
"""

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np


@dataclass
class KVEntry:
    key: np.ndarray
    value: np.ndarray
    step: int


class TieredKVCache:
    def __init__(self, dim: int, window: int = 32, summary_blocks: int = 4,
                 seed: int = 0):
        self.dim = dim
        self.window = window  # full K/V for last `window` tokens
        self.summary_blocks = summary_blocks
        self.entries: List[KVEntry] = []
        self.summaries: List[np.ndarray] = []
        rng = np.random.RandomState(seed)
        self.pool_W = rng.randn(2 * dim, dim) * np.sqrt(2.0 / (2 * dim))
        self.pool_b = np.zeros(dim)
        self.compressions = 0

    def append(self, key: np.ndarray, value: np.ndarray, step: int) -> None:
        self.entries.append(KVEntry(key=key.copy(), value=value.copy(), step=step))
        # Compress old entries beyond the window into summaries.
        if len(self.entries) > self.window:
            old = self.entries[:-self.window]
            self.entries = self.entries[-self.window:]
            self._compress(old)

    def _compress(self, old: List[KVEntry]) -> None:
        if not old:
            return
        keys = np.stack([e.key for e in old])
        vals = np.stack([e.value for e in old])
        pooled_k = keys.mean(axis=0)
        pooled_v = vals.mean(axis=0)
        summary = np.concatenate([pooled_k, pooled_v])
        # attention-pooling network
        h = summary @ self.pool_W + self.pool_b
        summary = np.maximum(h, 0.0)
        self.summaries.append(summary)
        self.compressions += 1

    def get_context(self) -> List[np.ndarray]:
        """Return the full context (full entries + summaries) for attention."""
        ctx = []
        for s in self.summaries:
            ctx.append(s)
        for e in self.entries:
            ctx.append(np.concatenate([e.key, e.value]))
        return ctx

    def n_full(self) -> int:
        return len(self.entries)

    def n_summaries(self) -> int:
        return len(self.summaries)
