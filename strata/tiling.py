"""Cache-aligned weight tiles for stratified residency.

In the prototype this simulates tiling and LRU residency; in the production
engine (ROADMAP.md) these become mmap'd, cache-aligned blocks loaded async.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np


@dataclass
class WeightTile:
    tile_id: str
    data: np.ndarray  # the actual weight slice
    n_bytes: int
    last_accessed: float = 0.0
    load_count: int = 0


class TileStore:
    """Holds weight tiles for one stratum and simulates cache residency."""

    def __init__(self, stratum_id: int, cache_budget_bytes: int):
        self.stratum_id = stratum_id
        self.cache_budget_bytes = cache_budget_bytes
        self.tiles: Dict[str, WeightTile] = {}
        self.loaded: Dict[str, WeightTile] = {}  # currently resident
        self.loaded_bytes = 0
        self.access_counter = 0.0
        self.loads = 0
        self.bytes_moved = 0.0

    def add_tile(self, tile_id: str, data: np.ndarray) -> None:
        n_bytes = int(data.nbytes)
        self.tiles[tile_id] = WeightTile(
            tile_id=tile_id, data=data, n_bytes=n_bytes,
        )

    def _evict_if_needed(self, needed_bytes: int) -> None:
        while self.loaded_bytes + needed_bytes > self.cache_budget_bytes and self.loaded:
            # LRU evict
            victim_id = min(self.loaded, key=lambda k: self.loaded[k].last_accessed)
            victim = self.loaded.pop(victim_id)
            self.loaded_bytes -= victim.n_bytes

    def access(self, tile_id: str, now: float) -> float:
        """Return bytes moved from RAM to serve this tile access."""
        self.access_counter = now
        if tile_id not in self.tiles:
            raise KeyError(f"tile {tile_id} not in stratum {self.stratum_id}")

        if tile_id in self.loaded:
            self.loaded[tile_id].last_accessed = now
            return 0.0  # cache hit, no RAM traffic

        tile = self.tiles[tile_id]
        self._evict_if_needed(tile.n_bytes)
        self.loaded[tile_id] = tile
        self.loaded_bytes += tile.n_bytes
        tile.last_accessed = now
        tile.load_count += 1
        self.loads += 1
        self.bytes_moved += tile.n_bytes
        return float(tile.n_bytes)

    def bytes_resident(self) -> int:
        return self.loaded_bytes


def split_matrix_into_tiles(matrix: np.ndarray, tile_rows: int, tile_cols: int,
                            prefix: str) -> List[WeightTile]:
    """Split a 2D weight matrix into cache-aligned tiles."""
    tiles: List[WeightTile] = []
    n_rows, n_cols = matrix.shape
    idx = 0
    for r0 in range(0, n_rows, tile_rows):
        for c0 in range(0, n_cols, tile_cols):
            block = matrix[r0:r0 + tile_rows, c0:c0 + tile_cols]
            tiles.append(WeightTile(
                tile_id=f"{prefix}_r{r0}_c{c0}",
                data=block.copy(),
                n_bytes=int(block.nbytes),
            ))
            idx += 1
    return tiles
