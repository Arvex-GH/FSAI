"""MicroRouter: per-token difficulty classifier resident in CPU L2 cache.

A tiny classifier (embedding projection -> hidden -> 3 logits) with <=1% of the
total parameters. It runs before the transformer body on every token and emits
difficulty in {EASY, MEDIUM, HARD}. Because it is small and fixed-shape it stays
resident in L2 and costs microseconds per token.
"""

from dataclasses import dataclass
import numpy as np

from .models import TokenDifficulty


@dataclass
class RouterConfig:
    dim: int
    hidden: int = 32
    n_classes: int = 3
    # Thresholds on the router's softmax / logit margin to assign classes.
    easy_threshold: float = 0.62
    hard_threshold: float = 0.42


class MicroRouter:
    def __init__(self, cfg: RouterConfig, seed: int = 0):
        self.cfg = cfg
        rng = np.random.RandomState(seed)
        # Small, fixed-size parameters so the router stays in L2.
        self.W1 = rng.randn(cfg.dim, cfg.hidden) * np.sqrt(2.0 / cfg.dim)
        self.b1 = np.zeros(cfg.hidden)
        self.W2 = rng.randn(cfg.hidden, cfg.n_classes) * np.sqrt(2.0 / cfg.hidden)
        self.b2 = np.zeros(cfg.n_classes)
        self.n_params = (self.W1.size + self.b1.size + self.W2.size + self.b2.size)

    def params_bytes(self, bytes_per_param: float = 4.0) -> float:
        return self.n_params * bytes_per_param

    def classify(self, hidden: np.ndarray) -> int:
        """hidden: (dim,) vector for the current token. Returns difficulty class."""
        h = hidden @ self.W1 + self.b1
        h = np.maximum(h, 0.0)  # ReLU
        logits = h @ self.W2 + self.b2
        logits = logits - logits.max()  # stability
        exp = np.exp(logits)
        probs = exp / exp.sum()

        # Difficulty assignment:
        #  - confident low-entropy prediction -> EASY
        #  - high entropy / uncertain -> HARD
        #  - in between -> MEDIUM
        p_max = float(probs.max())
        entropy = float(-np.sum(probs * np.log(probs + 1e-9)))
        entropy_norm = entropy / np.log(self.cfg.n_classes)

        if p_max >= self.cfg.easy_threshold and entropy_norm < 0.55:
            return TokenDifficulty.EASY
        if p_max <= self.cfg.hard_threshold or entropy_norm > 0.80:
            return TokenDifficulty.HARD
        return TokenDifficulty.MEDIUM

    def forward(self, hidden: np.ndarray) -> np.ndarray:
        """Return raw class probabilities for the token (used by confidence heads)."""
        h = hidden @ self.W1 + self.b1
        h = np.maximum(h, 0.0)
        logits = h @ self.W2 + self.b2
        logits = logits - logits.max()
        exp = np.exp(logits)
        return exp / exp.sum()
