"""StratifiedEngine: the STRATA inference orchestrator (prototype).

Wires together the micro-router, stratified body with confidence heads,
speculative draft pipeline, and tiered KV cache. Produces tokens and a timing
report based on the simulated roofline model.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .draft import SpeculativeDraft
from .kv import TieredKVCache
from .models import EngineStats, TokenDifficulty, TokenTrace
from .router import MicroRouter, RouterConfig
from .strata import Stratum, StratumConfig, ConfidenceHead
from .timing import Hardware, ModelSpec, RooflineModel, Workload


@dataclass
class EngineConfig:
    vocab_size: int = 512
    dim: int = 64
    n_heads: int = 4
    n_layers: int = 12
    strata: Tuple[str, ...] = ("early", "mid", "late")
    tile_rows: int = 64
    tile_cols: int = 64
    cache_budget_bytes: int = 256 * 1024
    router_hidden: int = 32
    draft_k: int = 3
    # Exit confidence thresholds per stratum (index = stratum).
    exit_thresholds: Tuple[float, ...] = (0.80, 0.70, 0.0)
    # Difficulty mix for the simulated workload.
    easy_share: float = 0.60
    medium_share: float = 0.30
    hard_share: float = 0.10
    # Hardware for roofline reporting.
    bandwidth_gb_s: float = 50.0
    bytes_per_param: float = 4.0  # 4-bit quantization


class StratifiedEngine:
    def __init__(self, cfg: EngineConfig, seed: int = 0,
                 hardware_name: str = "mid-end DDR5"):
        self.cfg = cfg
        self.seed = seed
        self.strata: List[Stratum] = []
        self.router: Optional[MicroRouter] = None
        self.confidence_heads: List[ConfidenceHead] = []
        self.output_head = None
        self.embed = None
        self.draft: Optional[SpeculativeDraft] = None
        self.kv: Optional[TieredKVCache] = None
        self.stats = EngineStats()
        self.traces: List[TokenTrace] = []
        self.hardware_name = hardware_name
        self._built = False

    # ------------------------------------------------------------------ build
    def build(self) -> None:
        rng = np.random.RandomState(self.seed)
        dim = self.cfg.dim
        n_strata = len(self.cfg.strata)
        layers_per_stratum = max(1, self.cfg.n_layers // n_strata)

        # Embedding + output head (kept resident; small relative to body).
        self.embed = rng.randn(self.cfg.vocab_size, dim) * np.sqrt(2.0 / self.cfg.vocab_size)
        self.output_head = rng.randn(dim, self.cfg.vocab_size) * np.sqrt(2.0 / dim)

        # Router (L2-resident).
        self.router = MicroRouter(
            RouterConfig(dim=dim, hidden=self.cfg.router_hidden),
            seed=self.seed,
        )

        # Build strata.
        for s in range(n_strata):
            scfg = StratumConfig(
                stratum_id=s,
                n_layers=layers_per_stratum,
                dim=dim,
                n_heads=self.cfg.n_heads,
                tile_rows=self.cfg.tile_rows,
                tile_cols=self.cfg.tile_cols,
                cache_budget_bytes=self.cfg.cache_budget_bytes,
            )
            stratum = Stratum(scfg, seed=self.seed + s)
            self.strata.append(stratum)
            # Confidence head per stratum (last one has no exit).
            self.confidence_heads.append(ConfidenceHead(dim, seed=self.seed + 100 + s))

        # Speculative draft on stratum 0.
        self.draft = SpeculativeDraft(self.strata[0], k=self.cfg.draft_k)

        # Tiered KV cache.
        self.kv = TieredKVCache(dim=dim, seed=self.seed)

        self._built = True

    def load_weights(self, dummy: bool = True) -> None:
        """Placeholder for real weight loading (GGUF/HF). `dummy` keeps random init."""
        if not self._built:
            self.build()
        # Real engine: load mmap'd tiles here. Prototype uses random init.

    # ---------------------------------------------------------------- forward
    def _logits(self, hidden: np.ndarray) -> np.ndarray:
        # hidden: (dim,) -> vocab logits
        return hidden @ self.output_head

    def _sample(
        self,
        logits: np.ndarray,
        temperature: float = 1.0,
        top_k: int = 0,
        repetition_penalty: float = 1.0,
        recent_ids: Optional[List[int]] = None,
    ) -> int:
        logits = logits.copy().astype(np.float64)

        # Repetition penalty: discourage re-emitting recent tokens.
        if repetition_penalty != 1.0 and recent_ids:
            for tid in set(recent_ids):
                if 0 <= tid < self.cfg.vocab_size:
                    if logits[tid] > 0:
                        logits[tid] /= repetition_penalty
                    else:
                        logits[tid] *= repetition_penalty

        # Top-k truncation.
        if top_k and 0 < top_k < self.cfg.vocab_size:
            kth = np.partition(logits, -top_k)[-top_k]
            logits[logits < kth] = -np.inf

        logits = logits / temperature
        logits = np.where(np.isfinite(logits), logits, -1e9)
        logits = logits - logits.max()
        exp = np.exp(logits)
        total = exp.sum()
        if total <= 0 or not np.isfinite(total):
            # Fallback: uniform.
            probs = np.full(self.cfg.vocab_size, 1.0 / self.cfg.vocab_size)
        else:
            probs = exp / total
        return int(np.random.choice(self.cfg.vocab_size, p=probs))

    def _run_strata(self, x: np.ndarray, difficulty: int, now: float,
                    stop_after: Optional[int] = None) -> Tuple[np.ndarray, int, float, float]:
        """Run strata up to the difficulty class or early exit.

        Returns (hidden, strata_reached, exited_early_flag, confidence, bytes_moved).
        """
        bytes_moved = 0.0
        strata_reached = 0
        exited_early = False
        confidence = 0.0

        max_stratum = {
            TokenDifficulty.EASY: 0,
            TokenDifficulty.MEDIUM: 1,
            TokenDifficulty.HARD: len(self.strata) - 1,
        }[difficulty]

        for s in range(len(self.strata)):
            if s > max_stratum:
                break
            x, b = self.strata[s].forward(x, now=now, access_tiles=True)
            bytes_moved += b
            strata_reached = s + 1

            # Confidence-gated early exit (not on the last stratum).
            if s < len(self.strata) - 1:
                conf = self.confidence_heads[s](x.mean(axis=0))
                confidence = conf
                if conf >= self.cfg.exit_thresholds[s]:
                    exited_early = True
                    break

        return x, strata_reached, exited_early, confidence, bytes_moved

    def generate_token(self, hidden: np.ndarray, difficulty: int,
                       now: float, temperature: float = 1.0, top_k: int = 0,
                       repetition_penalty: float = 1.0,
                       recent_ids: Optional[List[int]] = None) \
            -> Tuple[int, np.ndarray, TokenTrace]:
        """Process one token end-to-end. Returns (next_token_id, new_hidden, trace)."""
        token_id = len(self.traces)
        position = token_id

        # Keep hidden 2D (seq, dim) for the transformer body; 1D (dim,) for router.
        if hidden.ndim == 1:
            body_in = hidden.reshape(1, -1)
            router_in = hidden
        else:
            body_in = hidden
            router_in = hidden.mean(axis=0)

        # 1. Router classifies difficulty (L2-resident, cheap).
        difficulty = self.router.classify(router_in)

        # 2. Class stats.
        if difficulty == TokenDifficulty.EASY:
            self.stats.easy += 1
        elif difficulty == TokenDifficulty.MEDIUM:
            self.stats.medium += 1
        else:
            self.stats.hard += 1

        # 3. KV cache context (simulated).
        kv_in = body_in.mean(axis=0)
        self.kv.append(kv_in, kv_in, step=position)

        # 4. Run strata with possible early exit.
        x, strata_reached, exited_early, confidence, bytes_moved = self._run_strata(
            body_in, difficulty, now=now)

        # 5. Speculative draft / repair accounting.
        draft_hit = False
        repaired = False
        if difficulty == TokenDifficulty.HARD and self.draft is not None:
            # Hard tokens: draft proposes, verify in parallel.
            proposals = self.draft.draft(body_in, steps=1)
            actual, _, _, _, _ = self._run_strata(
                body_in, difficulty, now=now + 0.001)
            draft_hit = self.draft.verify(proposals[0], actual)
            if not draft_hit:
                # Fallback already computed above (actual). Extra latency simulated.
                bytes_moved += self.strata[-1].n_param_bytes() * 0.05
        elif exited_early and self.cfg.draft_k > 0:
            # Gray-zone exit: queue background repair (simulated, no user stall).
            repaired = self._maybe_repair(confidence)
            if repaired:
                self.stats.repairs += 1

        # 6. Output logits + sample.
        logits = self._logits(x.mean(axis=0))
        next_id = self._sample(
            logits,
            temperature=temperature,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            recent_ids=recent_ids,
        )

        # 7. New hidden for next step (embedding of sampled token + residual).
        new_hidden = self.embed[next_id].copy() + (x.mean(axis=0) * 0.1)

        # 8. Latency model: bytes / bandwidth + fixed RAM latency.
        bandwidth = self.cfg.bandwidth_gb_s * 1e9
        latency_ms = (bytes_moved / bandwidth) * 1000.0 + 0.02

        trace = TokenTrace(
            token_id=token_id,
            position=position,
            difficulty=difficulty,
            strata_reached=strata_reached,
            exited_early=exited_early,
            repaired=repaired,
            draft_hit=draft_hit,
            bytes_moved=bytes_moved,
            latency_ms=latency_ms,
            confidence=confidence,
        )
        self.traces.append(trace)
        self.stats.tokens += 1
        self.stats.total_bytes_moved += bytes_moved
        self.stats.total_latency_ms += latency_ms
        if exited_early:
            self.stats.early_exits += 1
        if draft_hit:
            self.stats.draft_hits += 1

        return next_id, new_hidden, trace

    def _maybe_repair(self, confidence: float) -> bool:
        """Simulate background speculative repair on gray-zone exits."""
        # Repair triggered when confidence is mid-range (not clearly correct).
        import random
        return random.Random(self.seed + len(self.traces)).random() < 0.15

    # ---------------------------------------------------------------- generate
    def generate(self, prompt_ids: List[int], max_new_tokens: int = 64,
                 temperature: float = 1.0) -> List[int]:
        """Generate tokens autoregressively."""
        if not self._built:
            self.build()

        # Initial hidden from prompt (mean of embeddings, then first stratum).
        x = self.embed[prompt_ids].copy() if len(prompt_ids) > 0 else \
            np.zeros((1, self.cfg.dim))

        # Prime the router / strata with the prompt.
        now = 0.0
        x, _, _, _, _ = self._run_strata(x, TokenDifficulty.HARD, now=now)
        now += 0.01

        generated: List[int] = []
        hidden = x
        for _ in range(max_new_tokens):
            next_id, hidden, _ = self.generate_token(hidden, TokenDifficulty.EASY,
                                                     now=now)
            now += 0.01
            generated.append(next_id)
        return generated

    def timing_report(self) -> str:
        """Produce a roofline report for this engine's configuration."""
        total_param_bytes = sum(s.n_param_bytes() for s in self.strata)
        total_param_bytes += self.embed.nbytes + self.output_head.nbytes

        n = len(self.strata)
        third = 1.0 / n
        model = ModelSpec(
            name="prototype",
            total_param_bytes=total_param_bytes,
            stratum_fractions=(third, third, third) if n == 3 else (1.0,),
        )
        hw = Hardware(name=self.hardware_name, bandwidth_gb_s=self.cfg.bandwidth_gb_s)
        wl = Workload(
            class_shares=(self.cfg.easy_share, self.cfg.medium_share,
                          self.cfg.hard_share),
            draft_hit=(0.55, 0.40, 0.05),
        )
        roofline = RooflineModel(hw, model, wl)
        result = roofline.evaluate()

        # Blend measured prototype stats with roofline prediction.
        lines = [
            "=== STRATA Engine Timing Report ===",
            f"Config   : dim={self.cfg.dim}, layers={self.cfg.n_layers}, "
            f"strata={len(self.cfg.strata)}, draft_k={self.cfg.draft_k}",
            f"Hardware : {hw.name} ({hw.bandwidth_gb_s} GB/s)",
            f"Model    : {result.model.total_param_bytes / 1e6:.1f} MB params",
            "",
            "Simulated run stats:",
            f"  Tokens       : {self.stats.tokens}",
            f"  Classes      : easy={self.stats.easy} medium={self.stats.medium} "
            f"hard={self.stats.hard}",
            f"  Early exits  : {self.stats.early_exits}",
            f"  Draft hits   : {self.stats.draft_hits}",
            f"  Repairs      : {self.stats.repairs}",
            f"  Bytes/token  : {self.stats.avg_bytes_per_token / 1e6:.3f} MB",
            f"  Blended tps  : {self.stats.blended_tps:.1f}",
            "",
            "Roofline prediction:",
            f"  Dense baseline : {result.bytes_per_token_dense / 1e6:.1f} MB/token "
            f"= {result.tps_dense:.1f} t/s",
            f"  STRATA blended : {result.bytes_per_token_strata / 1e6:.2f} MB/token "
            f"= {result.tps_strata:.1f} t/s",
            f"  Speedup        : {result.speedup:.2f}x",
            "",
            "Target: >= 100 t/s mid-end, >= 40-60 t/s low-end.",
        ]
        return "\n".join(lines)
