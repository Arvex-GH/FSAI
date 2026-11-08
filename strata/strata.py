"""Stratified transformer body with confidence heads.

The N transformer layers are split into S strata (early / mid / late). Each stratum
is stored as cache-aligned tiles; only strata needed by the current token's
difficulty class are loaded into the working buffer, so unused weights never incur
RAM traffic.

Each stratum ends with a confidence head (small MLP -> scalar [0,1]) that decides
whether the token can exit early.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .models import TokenDifficulty, TokenTrace
from .tiling import TileStore, split_matrix_into_tiles


@dataclass
class StratumConfig:
    stratum_id: int
    n_layers: int
    dim: int
    n_heads: int
    # Tile dimensions for weight sharding (rows x cols).
    tile_rows: int = 64
    tile_cols: int = 64
    # Cache budget for this stratum in bytes (simulated L2/L3 slice).
    cache_budget_bytes: int = 256 * 1024


class ConfidenceHead:
    """Small MLP producing an exit-confidence scalar in [0,1]."""

    def __init__(self, dim: int, seed: int = 0):
        rng = np.random.RandomState(seed)
        self.W1 = rng.randn(dim, dim // 2) * np.sqrt(2.0 / dim)
        self.b1 = np.zeros(dim // 2)
        self.W2 = rng.randn(dim // 2, 1) * np.sqrt(2.0 / (dim // 2))
        self.b2 = np.zeros(1)

    def __call__(self, hidden: np.ndarray) -> float:
        h = hidden @ self.W1 + self.b1
        h = np.maximum(h, 0.0)
        logit = float((h @ self.W2 + self.b2).reshape(-1)[0])
        logit = float(np.clip(logit, -60.0, 60.0))
        return float(1.0 / (1.0 + np.exp(-logit)))


class AttentionBlock:
    """A single toy transformer layer (attention + MLP + residual)."""

    def __init__(self, dim: int, n_heads: int, seed: int = 0, scale: float = 1.0):
        rng = np.random.RandomState(seed)
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        scale = scale * np.sqrt(2.0 / dim)
        self.W_q = rng.randn(dim, dim) * scale
        self.W_k = rng.randn(dim, dim) * scale
        self.W_v = rng.randn(dim, dim) * scale
        self.W_o = rng.randn(dim, dim) * scale
        self.W1 = rng.randn(dim, dim * 2) * scale
        self.b1 = np.zeros(dim * 2)
        self.W2 = rng.randn(dim * 2, dim) * scale
        self.b2 = np.zeros(dim)

    def forward(self, x: np.ndarray, cache: Optional[dict] = None) -> np.ndarray:
        # x: (seq, dim)
        q = x @ self.W_q
        k = x @ self.W_k
        v = x @ self.W_v
        # simple scaled dot-product attention (causal mask optional)
        scores = (q @ k.T) / np.sqrt(self.head_dim)
        scores = scores - scores.max(axis=-1, keepdims=True)
        exp = np.exp(scores)
        weights = exp / exp.sum(axis=-1, keepdims=True)
        attn = weights @ v
        out = x + attn @ self.W_o
        # MLP
        h = out @ self.W1 + self.b1
        h = np.maximum(h, 0.0)
        h = h @ self.W2 + self.b2
        out = out + h
        return out


class Stratum:
    """One stratum of the transformer body, tile-backed."""

    def __init__(self, cfg: StratumConfig, seed: int = 0):
        self.cfg = cfg
        self.blocks: List[AttentionBlock] = [
            AttentionBlock(cfg.dim, cfg.n_heads, seed=seed + i)
            for i in range(cfg.n_layers)
        ]
        self.confidence = ConfidenceHead(cfg.dim, seed=seed + 1000)
        self.tiles = TileStore(cfg.stratum_id, cfg.cache_budget_bytes)
        self._build_tiles(seed)

    def _build_tiles(self, seed: int) -> None:
        """Shard every block's weights into tiles (simulated residency)."""
        for bi, block in enumerate(self.blocks):
            prefix = f"s{self.cfg.stratum_id}_b{bi}"
            for name, mat in (
                ("W_q", block.W_q), ("W_k", block.W_k), ("W_v", block.W_v),
                ("W_o", block.W_o), ("W1", block.W1), ("W2", block.W2),
            ):
                for tile in split_matrix_into_tiles(
                    mat, self.cfg.tile_rows, self.cfg.tile_cols,
                    f"{prefix}_{name}",
                ):
                    self.tiles.add_tile(tile.tile_id, tile.data)

    def forward(self, x: np.ndarray, now: float,
                access_tiles: bool = True) -> Tuple[np.ndarray, float]:
        """Run all blocks in this stratum.

        Returns (output, bytes_moved). If access_tiles, every block access
        simulates loading its tiles from RAM (bytes moved).
        """
        bytes_moved = 0.0
        # Access a representative tile per block to simulate residency traffic.
        for bi, block in enumerate(self.blocks):
            if access_tiles and self.tiles.tiles:
                # Simulate touching tiles for this block.
                tile_ids = [t.tile_id for t in self.tiles.tiles.values()
                            if t.tile_id.startswith(f"s{self.cfg.stratum_id}_b{bi}_")]
                if tile_ids:
                    # Charge for one tile per block access (representative).
                    bytes_moved += self.tiles.access(tile_ids[0], now)
            x = block.forward(x)
        return x, bytes_moved

    def n_param_bytes(self) -> float:
        total = 0.0
        for block in self.blocks:
            for mat in (block.W_q, block.W_k, block.W_v, block.W_o,
                        block.W1, block.W2):
                total += mat.nbytes
        return total

    def n_params(self) -> int:
        total = 0
        for block in self.blocks:
            for mat in (block.W_q, block.W_k, block.W_v, block.W_o,
                        block.W1, block.W2):
                total += mat.size
        return total
