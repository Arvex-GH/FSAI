"""Recursive speculative drafting pipeline.

The early stratum (stratum 0) runs `k` steps ahead as a draft model, proposing
tokens t+1..t+k. Mid/late strata verify only Hard tokens in parallel with the next
token's stratum-0 work. Draft hits are accepted in one step; misses fall back to
the normal path.
"""

from typing import List, Optional

import numpy as np

from .strata import Stratum


class SpeculativeDraft:
    def __init__(self, draft_stratum: Stratum, k: int = 3):
        self.draft_stratum = draft_stratum
        self.k = k
        self.hits = 0
        self.misses = 0
        self.runs = 0

    def draft(self, hidden: np.ndarray, steps: int) -> List[np.ndarray]:
        """Run the draft stratum `steps` ahead, returning proposed hidden states."""
        proposals: List[np.ndarray] = []
        x = hidden.copy()
        for _ in range(steps):
            x, _ = self.draft_stratum.forward(x, now=0.0, access_tiles=False)
            proposals.append(x.copy())
        return proposals

    def verify(self, proposed: np.ndarray, actual: np.ndarray,
               threshold: float = 0.90) -> bool:
        """Cosine similarity check: accept draft if close enough to actual."""
        a = proposed.reshape(-1)
        b = actual.reshape(-1)
        denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-9
        sim = float(a @ b / denom)
        if sim >= threshold:
            self.hits += 1
        else:
            self.misses += 1
        self.runs += 1
        return sim >= threshold

    @property
    def hit_rate(self) -> float:
        return self.hits / max(1, self.runs)
