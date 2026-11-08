"""FWI Engine: Weight Fabrication Inference with STRATA routing.

Combines STRATA's per-token stratum routing with Weight Fabrication's
on-demand weight synthesis. Within each stratum, layers use Weight
Fabricators instead of stored matrices — zero weight bytes moved from RAM.

The two effects multiply:
  STRATA: load fewer strata per token
  WFI:    load zero stored weights within loaded strata
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from .fabricator import FabricatorConfig, WeightFabricator
from .kv import TieredKVCache
from .models import EngineStats, TokenDifficulty, TokenTrace
from .router import MicroRouter, RouterConfig


@dataclass
class FWIConfig:
    vocab_size: int = 256
    dim: int = 64
    n_heads: int = 4
    n_layers: int = 12
    strata: Tuple[str, ...] = ("early", "mid", "late")
    rank: int = 8
    modulator_hidden: int = 32
    router_hidden: int = 32
    exit_thresholds: Tuple[float, ...] = (0.80, 0.70, 0.0)
    easy_share: float = 0.60
    medium_share: float = 0.30
    hard_share: float = 0.10
    bandwidth_gb_s: float = 25.0  # DDR4-3200
    output_dim: Optional[int] = None


class FWIEngine:
    """Weight Fabrication Inference engine with STRATA routing."""

    def __init__(self, cfg: FWIConfig, seed: int = 0,
                 hardware_name: str = "DDR4-3200 + RTX 2060 Super"):
        self.cfg = cfg
        self.seed = seed
        self.strata: List[List[WeightFabricator]] = []
        self.strata_modulators: List[np.ndarray] = []
        self.router: Optional[MicroRouter] = None
        self.embed: Optional[np.ndarray] = None
        self.output_head: Optional[np.ndarray] = None
        self.confidence_heads: List = []
        self.kv: Optional[TieredKVCache] = None
        self.stats = EngineStats()
        self.traces: List[TokenTrace] = []
        self.hardware_name = hardware_name
        self._built = False

    # ------------------------------------------------------------------ build
    def build(self) -> None:
        rng = np.random.RandomState(self.seed)
        d = self.cfg.dim
        n_strata = len(self.cfg.strata)
        layers_per_stratum = max(1, self.cfg.n_layers // n_strata)

        # Embedding + output (small, stored).
        out_dim = self.cfg.output_dim or self.cfg.vocab_size
        self.embed = rng.randn(self.cfg.vocab_size, d) * np.sqrt(2.0 / self.cfg.vocab_size)
        self.output_head = rng.randn(d, out_dim) * np.sqrt(2.0 / d)

        # Router (STRATA).
        self.router = MicroRouter(RouterConfig(dim=d, hidden=self.cfg.router_hidden),
                                  seed=self.seed)

        # Build strata with Weight Fabricators.
        for s in range(n_strata):
            layer_seeds = [self.seed + 1000 + s * 100 + i for i in range(layers_per_stratum)]
            stratum_fabs = [
                WeightFabricator(
                    FabricatorConfig(
                        dim=d, rank=self.cfg.rank,
                        modulator_hidden=self.cfg.modulator_hidden,
                        seed=self.seed + s,
                    ),
                    layer_seed=ls,
                )
                for ls in layer_seeds
            ]
            self.strata.append(stratum_fabs)

        # Confidence heads per stratum.
        for s in range(n_strata):
            head = self._make_confidence_head(d, self.seed + 200 + s)
            self.confidence_heads.append(head)

        # KV cache (from STRATA).
        self.kv = TieredKVCache(dim=d, seed=self.seed)

        self._built = True

    @staticmethod
    def _make_confidence_head(dim: int, seed: int):
        rng = np.random.RandomState(seed)
        W1 = rng.randn(dim, dim // 2) * np.sqrt(2.0 / dim)
        b1 = np.zeros(dim // 2)
        W2 = rng.randn(dim // 2, 1) * np.sqrt(2.0 / (dim // 2))
        b2 = np.zeros(1)
        return (W1, b1, W2, b2)

    def _confidence(self, head, hidden: np.ndarray) -> float:
        W1, b1, W2, b2 = head
        h = hidden @ W1 + b1
        h = np.maximum(h, 0.0)
        logit = float((h @ W2 + b2).reshape(-1)[0])
        logit = float(np.clip(logit, -60.0, 60.0))
        return float(1.0 / (1.0 + np.exp(-logit)))

    # ---------------------------------------------------------------- forward
    def _logits(self, hidden: np.ndarray) -> np.ndarray:
        return hidden @ self.output_head

    def _sample(self, logits: np.ndarray, temperature: float = 1.0,
                top_k: int = 0, repetition_penalty: float = 1.0,
                recent_ids: Optional[List[int]] = None) -> int:
        logits = logits.copy().astype(np.float64)
        if repetition_penalty != 1.0 and recent_ids:
            for tid in set(recent_ids):
                if 0 <= tid < self.cfg.vocab_size:
                    if logits[tid] > 0:
                        logits[tid] /= repetition_penalty
                    else:
                        logits[tid] *= repetition_penalty
        if top_k and 0 < top_k < self.cfg.vocab_size:
            kth = np.partition(logits, -top_k)[-top_k]
            logits[logits < kth] = -np.inf
        logits = logits / temperature
        logits = np.where(np.isfinite(logits), logits, -1e9)
        logits = logits - logits.max()
        exp = np.exp(logits)
        total = exp.sum()
        if total <= 0 or not np.isfinite(total):
            probs = np.full(self.cfg.vocab_size, 1.0 / self.cfg.vocab_size)
        else:
            probs = exp / total
        return int(np.random.choice(self.cfg.vocab_size, p=probs))

    def _run_stratum(self, x: np.ndarray, stratum_id: int, context: np.ndarray,
                     now: float) -> Tuple[np.ndarray, float]:
        """Run all fabricator layers in one stratum.

        Returns (output, bytes_moved). bytes_moved is near-zero: only
        activation and modulator traffic; weights are fabricated in-cache.
        """
        bytes_moved = 0.0
        for fab in self.strata[stratum_id]:
            # x: (seq, d). context: (d,) mean-pooled.
            x = fab.forward(x, context)
            # Stored bytes: this fabricator's spec is resident; no new RAM traffic.
            # We charge only for activation reads (simulated).
            bytes_moved += x.nbytes * 0.01  # tiny activation traffic
        return x, bytes_moved

    def _run_strata(self, x: np.ndarray, difficulty: int, context: np.ndarray,
                    now: float) -> Tuple[np.ndarray, int, bool, float, float]:
        """Run strata up to difficulty class or confidence early exit."""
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
            x, b = self._run_stratum(x, s, context, now=now)
            bytes_moved += b
            strata_reached = s + 1

            # Confidence-gated early exit (not on last stratum).
            if s < len(self.strata) - 1:
                conf = self._confidence(self.confidence_heads[s], x.mean(axis=0))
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
        """Process one token end-to-end via weight fabrication."""
        token_id = len(self.traces)
        position = token_id

        if hidden.ndim == 1:
            body_in = hidden.reshape(1, -1)
            router_in = hidden
        else:
            body_in = hidden
            router_in = hidden.mean(axis=0)

        # 1. Router classifies difficulty.
        difficulty = self.router.classify(router_in)

        if difficulty == TokenDifficulty.EASY:
            self.stats.easy += 1
        elif difficulty == TokenDifficulty.MEDIUM:
            self.stats.medium += 1
        else:
            self.stats.hard += 1

        # 2. KV cache.
        kv_in = body_in.mean(axis=0)
        self.kv.append(kv_in, kv_in, step=position)

        # 3. Context for modulation: mean-pooled hidden.
        context = body_in.mean(axis=0)

        # 4. Run strata with weight fabrication (zero weight bandwidth).
        x, strata_reached, exited_early, confidence, bytes_moved = self._run_strata(
            body_in, difficulty, context, now=now)

        # 5. Speculative draft / repair accounting (from STRATA).
        draft_hit = False
        repaired = False
        if difficulty == TokenDifficulty.HARD:
            proposals = self._draft_proposal(body_in, now=now + 0.001)
            actual, _, _, _, _ = self._run_strata(body_in, difficulty, context,
                                                   now=now + 0.002)
            draft_hit = self._verify_draft(proposals, actual)
        elif exited_early:
            repaired = self._maybe_repair(confidence)
            if repaired:
                self.stats.repairs += 1

        # 6. Output + sample.
        logits = self._logits(x.mean(axis=0))
        next_id = self._sample(logits, temperature=temperature, top_k=top_k,
                               repetition_penalty=repetition_penalty,
                               recent_ids=recent_ids)

        new_hidden = self.embed[next_id].copy() + (x.mean(axis=0) * 0.1)

        # 7. Latency: near-zero weight bandwidth + activation traffic.
        bandwidth = self.cfg.bandwidth_gb_s * 1e9
        latency_ms = (bytes_moved / bandwidth) * 1000.0 + 0.01

        trace = TokenTrace(
            token_id=token_id, position=position, difficulty=difficulty,
            strata_reached=strata_reached, exited_early=exited_early,
            repaired=repaired, draft_hit=draft_hit, bytes_moved=bytes_moved,
            latency_ms=latency_ms, confidence=confidence,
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

    def _draft_proposal(self, x: np.ndarray, now: float) -> np.ndarray:
        """Draft proposal using stratum 0 fabricators (fast path)."""
        x_out, _ = self._run_stratum(x, 0, x.mean(axis=0), now=now)
        return x_out

    def _verify_draft(self, proposed: np.ndarray, actual: np.ndarray,
                      threshold: float = 0.90) -> bool:
        a = proposed.reshape(-1); b = actual.reshape(-1)
        denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-9
        sim = float(a @ b / denom)
        return sim >= threshold

    def _maybe_repair(self, confidence: float) -> bool:
        import random
        return random.Random(self.seed + len(self.traces)).random() < 0.15

    # ---------------------------------------------------------------- generate
    def generate(self, prompt_ids: List[int], max_new_tokens: int = 64,
                 temperature: float = 1.0, top_k: int = 0,
                 repetition_penalty: float = 1.2) -> List[int]:
        if not self._built:
            self.build()

        x = self.embed[prompt_ids].copy() if len(prompt_ids) > 0 else \
            np.zeros((1, self.cfg.dim))
        now = 0.0
        x, _, _, _, _ = self._run_strata(x, TokenDifficulty.HARD, x.mean(axis=0),
                                         now=now)
        now += 0.01

        hidden = x
        generated: List[int] = []
        for _ in range(max_new_tokens):
            next_id, hidden, _ = self.generate_token(hidden, TokenDifficulty.EASY,
                                                      now=now, temperature=temperature,
                                                      top_k=top_k,
                                                      repetition_penalty=repetition_penalty)
            now += 0.01
            generated.append(next_id)
        return generated

    def stored_bytes(self) -> float:
        """Total bytes stored for all fabricator specs (not dense weights)."""
        total = self.embed.nbytes + self.output_head.nbytes
        for stratum in self.strata:
            for fab in stratum:
                total += fab.n_stored_bytes()
        return total

    def dense_equivalent_bytes(self) -> float:
        """Bytes if all fabricator layers were stored as dense matrices."""
        total = self.embed.nbytes + self.output_head.nbytes
        d = self.cfg.dim
        n_layers = sum(len(s) for s in self.strata)
        total += n_layers * d * d * 4
        return total

    def bandwidth_report(self) -> str:
        stored = self.stored_bytes()
        dense_eq = self.dense_equivalent_bytes()
        ratio = stored / dense_eq if dense_eq > 0 else 0

        lines = [
            "=== FWI Bandwidth Report ===",
            f"Hardware : {self.hardware_name} ({self.cfg.bandwidth_gb_s} GB/s)",
            f"Config   : dim={self.cfg.dim}, layers={self.cfg.n_layers}, "
            f"strata={len(self.cfg.strata)}, rank={self.cfg.rank}",
            "",
            "Storage comparison:",
            f"  FWI stored      : {stored / 1e6:.2f} MB (fabricator specs only)",
            f"  Dense equivalent: {dense_eq / 1e6:.2f} MB (all weight matrices)",
            f"  Compression     : {1/ratio:.0f}x smaller storage",
            f"  Weight bytes/token : ~0 (fabricated in-cache)",
            "",
            "Simulated run stats:",
            f"  Tokens       : {self.stats.tokens}",
            f"  Classes      : easy={self.stats.easy} medium={self.stats.medium} "
            f"hard={self.stats.hard}",
            f"  Early exits  : {self.stats.early_exits}",
            f"  Draft hits   : {self.stats.draft_hits}",
            f"  Repairs      : {self.stats.repairs}",
            f"  Bytes/token  : {self.stats.avg_bytes_per_token / 1e6:.4f} MB",
            f"  Blended tps  : {self.stats.blended_tps:.1f}",
            "",
            "Target: >= 100 t/s mid-end (DDR4-3200 + RTX 2060 Super).",
        ]
        return "\n".join(lines)
