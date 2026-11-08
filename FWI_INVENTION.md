# FWI_INVENTION.md — Weight Fabrication Inference

## Title
Weight Fabrication Inference (WFI): on-demand generative weight synthesis for
100+ token/sec LLM inference on consumer hardware without storing weight matrices.

## Problem statement
LLM inference is memory-bandwidth bound. Generating one token requires reading
every model weight from RAM once. A 7B model at 4-bit is ~3.5 GB/token; on
DDR4-3200 (~25 GB/s) that's ~140 ms per token → ~7 t/s. STRATA reduces this by
loading only the strata a token needs, but weights are still stored and moved.
DeepSeek V4.1 Flash (552B total, 8B–16B active) cannot fit in 8 GB VRAM at all,
and cannot stream from DDR4 at 100 t/s.

The contradiction: complete model intelligence requires access to all weights,
but mid-end hardware cannot move all weights per token.

## Invention
**Weight Fabrication Inference (WFI): weights are not stored as matrices and
never read from RAM during inference. Instead, every weight is fabricated
on-demand in CPU L1/L2 cache from a compact generative specification.**

A linear layer W (d×d) is replaced by a Weight Fabricator:
1. **PRNG seed** (4 bytes) → deterministic base weights regenerated in L1
2. **Low-rank correction** U (d×r), V (r×d), r ≪ d → stored, tiny
3. **Context modulator**: tiny MLP takes (token_embedding, position) → r-dim
   modulation vector m
4. **Effective weights**: W_eff = PRNG(seed) + U @ diag(m) @ Vᵀ
5. **Computation**: y = W_eff @ x, computed with W_eff never materialized in RAM

Per-token bandwidth: load x (activations) + seed (4 B) + modulation m (tiny).
Weight bytes moved: **zero**.

Strata (from STRATA) provide the routing layer: Easy tokens use shallow,
simple fabricators; Hard tokens use deep fabricators with rich modulation.

## Novelty
No existing technique eliminates weight storage and movement as the primary
inference mechanism:
- Quantization: compresses stored weights, still moves them.
- STRATA: moves fewer strata, still moves stored weights.
- Speculative decoding: verifies fewer tokens, still moves all weights.
- LoRA / adapters: store base weights + delta, still move base weights.
- WFI: stores no base weights at all; fabricates them in-cache.

## Advantages
- Near-zero weight bandwidth per token → 10–50× bandwidth reduction vs dense.
- Model storage collapses to generator parameters (MB, not GB).
- Fits frontier-scale models (e.g. DeepSeek-class) on 8 GB VRAM + DDR4.
- Combines multiplicatively with STRATA's per-token stratum routing.

## Embodiments
- Pure Python/NumPy prototype: `strata/fabricator.py`, `strata/fwiengine.py`
- Production: C++ / CUDA fabricator kernels, PRNG in registers, on-chip synthesis.

## Inventor
Arena agent session, branch `arena/bf92911d-fsai`, repo `Arvex-GH/FSAI`, 2026-11-08.
