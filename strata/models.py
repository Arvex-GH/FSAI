"""Data structures for the STRATA prototype."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional


class TokenDifficulty:
    EASY = 0
    MEDIUM = 1
    HARD = 2

    NAMES = {0: "EASY", 1: "MEDIUM", 2: "HARD"}

    @classmethod
    def name(cls, d: int) -> str:
        return cls.NAMES.get(d, f"UNKNOWN({d})")


@dataclass
class TokenTrace:
    """Per-token record produced by the engine."""

    token_id: int
    position: int
    difficulty: int  # TokenDifficulty
    strata_reached: int  # how many strata were executed (0..S)
    exited_early: bool
    repaired: bool
    draft_hit: bool
    bytes_moved: float  # simulated RAM bytes for this token
    latency_ms: float  # simulated latency for this token
    confidence: float  # exit confidence at the stratum where it stopped

    @property
    def difficulty_name(self) -> str:
        return TokenDifficulty.name(self.difficulty)


@dataclass
class EngineStats:
    """Aggregate engine statistics."""

    tokens: int = 0
    easy: int = 0
    medium: int = 0
    hard: int = 0
    early_exits: int = 0
    repairs: int = 0
    draft_hits: int = 0
    total_bytes_moved: float = 0.0
    total_latency_ms: float = 0.0
    stratum_loads: Dict[int, int] = field(default_factory=dict)

    @property
    def avg_bytes_per_token(self) -> float:
        return self.total_bytes_moved / max(1, self.tokens)

    @property
    def avg_latency_ms(self) -> float:
        return self.total_latency_ms / max(1, self.tokens)

    @property
    def blended_tps(self) -> float:
        if self.total_latency_ms <= 0:
            return 0.0
        return 1000.0 * self.tokens / self.total_latency_ms

    @property
    def class_shares(self) -> Dict[str, float]:
        n = max(1, self.tokens)
        return {
            "easy": self.easy / n,
            "medium": self.medium / n,
            "hard": self.hard / n,
        }
