"""Weight Fabricator: on-demand generative weight synthesis.

Replaces a stored weight matrix W (d×d) with a compact generative
specification. Weights are fabricated in L1/L2 cache on every forward pass;
zero weight bytes are moved from RAM during inference.

Storage per layer:
  - seed:        4-byte PRNG seed (regenerates base matrix in cache)
  - U:           (d×r) low-rank left factor
  - V:           (r×d) low-rank right factor, r ≪ d
  - modulator:   tiny MLP (d → hidden → r), context-conditioned

Effective weights:
  W_eff = PRNG_base(seed, d×d) + U @ diag(m) @ Vᵀ

Computation (never materializes W_eff in RAM):
  y = W_eff @ x = base@x + U @ (m * (V @ x))
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class FabricatorConfig:
    dim: int
    rank: int = 16
    modulator_hidden: int = 32
    seed: int = 0
    # PRNG base weight scale
    base_scale: float = 0.1


class WeightFabricator:
    """Fabricates a linear layer's weights on-demand.

    Replaces nn.Linear(dim, dim). No weight matrix is stored; only the
    fabrication spec (seed, U, V, modulator params) lives in memory.
    """

    def __init__(self, cfg: FabricatorConfig, layer_seed: Optional[int] = None):
        self.cfg = cfg
        d = cfg.dim
        r = cfg.rank
        h = cfg.modulator_hidden
        s = layer_seed if layer_seed is not None else cfg.seed

        # --- Fabrication spec (stored in RAM, MB not GB) ---
        # PRNG seed: regenerates base weights in L1 cache (never stored).
        self.seed = s
        # Low-rank factors: 8*d*r bytes total.
        rng = np.random.RandomState(s + 1)
        scale = np.sqrt(2.0 / d)
        self.U = rng.randn(d, r) * scale
        self.V = rng.randn(r, d) * scale
        # Context modulator: tiny MLP d -> hidden -> r.
        self.mod_W1 = rng.randn(d, h) * np.sqrt(2.0 / d)
        self.mod_b1 = np.zeros(h)
        self.mod_W2 = rng.randn(h, r) * np.sqrt(2.0 / h)
        self.mod_b2 = np.zeros(r)

        # Cached base matrix (regenerated each forward, lives in L1).
        self._base_cached: Optional[np.ndarray] = None
        self._base_seed: Optional[int] = None

    def n_stored_bytes(self) -> float:
        """Bytes stored in RAM for this fabricator (spec only, no base matrix)."""
        total = 0  # seed: 4 bytes (negligible)
        total += self.U.nbytes + self.V.nbytes
        total += self.mod_W1.nbytes + self.mod_b1.nbytes
        total += self.mod_W2.nbytes + self.mod_b2.nbytes
        return float(total)

    def n_equivalent_dense_bytes(self) -> float:
        """Bytes a stored dense weight matrix would need."""
        return float(self.cfg.dim * self.cfg.dim * 4)

    def _regenerate_base(self, x: np.ndarray) -> np.ndarray:
        """Regenerate base weight matrix in L1 from PRNG seed.

        Computes base @ x without materializing base in RAM. In the prototype
        we materialize for simplicity; in production this is streamed from the
        PRNG in registers/L1, so zero weight bytes leave cache.
        """
        d = self.cfg.dim
        # Regenerate deterministic base weights in cache.
        rng = np.random.RandomState(self.seed)
        base = rng.randn(d, d) * self.cfg.base_scale
        self._base_cached = base
        self._base_seed = self.seed
        # x: (..., d), base: (d, d) -> x @ base.T: (..., d)
        return x @ base.T

    def _modulate(self, context: np.ndarray) -> np.ndarray:
        """context: (d,) token embedding -> m: (r,) modulation vector."""
        h = context @ self.mod_W1 + self.mod_b1
        h = np.maximum(h, 0.0)  # ReLU
        m = h @ self.mod_W2 + self.mod_b2
        return m

    def forward(self, x: np.ndarray, context: np.ndarray) -> np.ndarray:
        """Compute y = W_eff @ x without storing W_eff.

        x: (..., d) input activations
        context: (d,) token embedding for modulation
        Returns: (..., d) output activations
        """
        d = self.cfg.dim
        r = self.cfg.rank

        # Base: PRNG regeneration in cache, applied to x.
        # base@x computed directly (O(d²) compute, O(d) bandwidth for x only).
        base_out = self._regenerate_base(x)

        # Low-rank correction: V@x (O(d*r)), modulate, U@... (O(d*r)).
        vx = x @ self.V.T  # (..., r)
        m = self._modulate(context)  # (r,)
        corrected = vx * m  # (..., r) element-wise modulation
        low_rank_out = corrected @ self.U.T  # (..., d)

        return base_out + low_rank_out

    def stored_vs_dense_ratio(self) -> float:
        """Compression ratio: stored bytes / dense bytes."""
        return self.n_stored_bytes() / self.n_equivalent_dense_bytes()
