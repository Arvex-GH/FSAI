"""Roofline / timing model for STRATA.

Implements the bandwidth-bound speedup model from MATH.md so the prototype can
report predicted tokens/sec for a given hardware configuration and stratum
layout. All numbers are *simulated predictions*, not wall-clock measurements.
"""

from dataclasses import dataclass, field
from typing import Dict


@dataclass
class Hardware:
    """Target hardware characteristics."""

    name: str
    # Effective usable memory bandwidth in GB/s (DDR4 ~30-40, DDR5 ~50-60).
    bandwidth_gb_s: float
    # Latency to first byte of a cache miss, ms (simulated fixed cost).
    ram_latency_ms: float = 0.05


@dataclass
class ModelSpec:
    """Model / stratum layout."""

    name: str
    # Total parameter bytes (e.g. 7B @ 4-bit = 3.5e9).
    total_param_bytes: float
    # Fraction of params in each stratum, summing to 1.0.
    stratum_fractions: tuple = (1 / 3, 1 / 3, 1 / 3)
    # KV-cache bytes per token (small relative to weights).
    kv_bytes_per_token: float = 256.0


@dataclass
class Workload:
    """Token difficulty mix and drafting behavior."""

    # Share of tokens in each class (easy, medium, hard), summing to 1.0.
    class_shares: tuple = (0.60, 0.30, 0.10)
    # Early-exit probability per stratum (index = stratum reached).
    exit_prob: tuple = (0.85, 0.60, 0.0)
    # Draft hit rate per class (fraction served without full verification).
    draft_hit: tuple = (0.55, 0.40, 0.05)
    # Additional traffic reduction from tiered KV summarization (0..1).
    kv_reduction: float = 0.25


@dataclass
class RooflineResult:
    """Result of a roofline evaluation."""

    hardware: Hardware
    model: ModelSpec
    workload: Workload
    bytes_per_token_dense: float
    bytes_per_token_strata: float
    speedup: float
    tps_dense: float
    tps_strata: float
    per_class_bytes: Dict[int, float] = field(default_factory=dict)
    per_class_tps: Dict[int, float] = field(default_factory=dict)


class RooflineModel:
    """Computes the STRATA bandwidth roofline.

    See MATH.md for the full derivation.
    """

    # Strata reached per difficulty class: easy->{0}, medium->{0,1}, hard->{0,1,2}.
    _STRATA_BY_CLASS = {
        0: (0,),
        1: (0, 1),
        2: (0, 1, 2),
    }

    def __init__(self, hardware: Hardware, model: ModelSpec, workload: Workload):
        self.hardware = hardware
        self.model = model
        self.workload = workload

    def evaluate(self) -> RooflineResult:
        hw = self.hardware
        model = self.model
        wl = self.workload

        total_bytes = model.total_param_bytes

        # --- Dense baseline: every token reads every weight. ---
        bytes_per_token_dense = total_bytes
        tps_dense = (hw.bandwidth_gb_s * 1e9) / bytes_per_token_dense

        # --- STRATA per-class bytes. ---
        per_class_bytes: Dict[int, float] = {}
        blended_bytes = 0.0

        for cls_idx, share in enumerate(wl.class_shares):
            strata = self._STRATA_BY_CLASS[cls_idx]
            # Weight bytes = sum of stratum fractions actually reached.
            weight_frac = sum(model.stratum_fractions[s] for s in strata)
            weight_bytes = weight_frac * total_bytes

            # Draft hits skip verification traffic for this token.
            draft_factor = 1.0 - wl.draft_hit[cls_idx]

            # KV traffic (small), reduced by tiered summarization.
            kv_bytes = model.kv_bytes_per_token * (1.0 - wl.kv_reduction)

            cls_bytes = weight_bytes * draft_factor + kv_bytes
            per_class_bytes[cls_idx] = cls_bytes
            blended_bytes += share * cls_bytes

        speedup = bytes_per_token_dense / blended_bytes if blended_bytes > 0 else 0.0
        bytes_per_sec = hw.bandwidth_gb_s * 1e9
        tps_strata = bytes_per_sec / blended_bytes if blended_bytes > 0 else 0.0

        # Per-class tps (each class served at its own byte cost).
        per_class_tps: Dict[int, float] = {}
        for cls_idx in range(3):
            b = per_class_bytes[cls_idx]
            per_class_tps[cls_idx] = bytes_per_sec / b if b > 0 else 0.0

        return RooflineResult(
            hardware=hw,
            model=model,
            workload=wl,
            bytes_per_token_dense=bytes_per_token_dense,
            bytes_per_token_strata=blended_bytes,
            speedup=speedup,
            tps_dense=tps_dense,
            tps_strata=tps_strata,
            per_class_bytes=per_class_bytes,
            per_class_tps=per_class_tps,
        )

    def report(self) -> str:
        r = self.evaluate()
        lines = [
            "=== STRATA Roofline / Timing Model ===",
            f"Hardware : {r.hardware.name} ({r.hardware.bandwidth_gb_s} GB/s)",
            f"Model    : {r.model.name} ({r.model.total_param_bytes / 1e9:.2f} GB params)",
            "",
            "Per-token RAM traffic:",
            f"  Dense baseline : {r.bytes_per_token_dense / 1e6:.1f} MB/token",
            f"  STRATA blended : {r.bytes_per_token_strata / 1e6:.2f} MB/token",
            f"  Speedup        : {r.speedup:.2f}x",
            "",
            "Per-class breakdown:",
        ]
        names = {0: "EASY", 1: "MEDIUM", 2: "HARD"}
        for cls_idx in range(3):
            share = r.workload.class_shares[cls_idx]
            lines.append(
                f"  {names[cls_idx]:6s} share={share:.0%} "
                f"bytes={r.per_class_bytes[cls_idx] / 1e6:.2f} MB "
                f"tps={r.per_class_tps[cls_idx]:.0f}"
            )
        lines += [
            "",
            "Tokens/sec:",
            f"  Dense  : {r.tps_dense:.1f} t/s",
            f"  STRATA : {r.tps_strata:.1f} t/s",
        ]
        return "\n".join(lines)
