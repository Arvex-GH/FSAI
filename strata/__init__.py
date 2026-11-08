"""STRATA — Stratified Token-Routed Adaptive Inference.

Prototype simulator demonstrating per-token stratified weight residency,
confidence-gated early exit, pipelined speculative drafting, and tiered KV
cache for 100-token/sec LLM inference on consumer hardware.
"""

from .engine import StratifiedEngine, EngineConfig
from .models import TokenDifficulty, TokenTrace
from .timing import RooflineModel

__all__ = [
    "StratifiedEngine",
    "EngineConfig",
    "TokenDifficulty",
    "TokenTrace",
    "RooflineModel",
]

__version__ = "0.1.0"
