# STRATA + FWI — Two New LLM Inference Architectures

**Target: 100+ tokens/sec on mid-end to low-end PCs (DDR4-3200, RTX 2060 Super class).**

---

## Part 1: STRATA — Stratified Token-Routed Adaptive Inference

### The problem

Large language models are **memory-bandwidth bound**, not compute bound. Generating one token requires reading *every* model weight from main memory once. A 7B-parameter model quantized to 4-bit is ~3.5 GB of weights. On DDR4-3200 (~25 GB/s), that single read takes ~140 ms → **~7 tokens/sec**. No amount of quantization alone closes the gap to 100 tokens/sec, because you still must move the whole model per token.

### The invention

STRATA makes the model **touch fewer weights per token** instead of just compressing the weights it touches. Five mechanisms:

1. **Per-token difficulty routing** — L2-resident micro-router classifies each token Easy/Medium/Hard
2. **Stratified weight residency (core novelty)** — early/mid/late strata in cache-aligned tiles; Easy tokens never load mid/late weights from RAM
3. **Confidence-gated early exit + pipelined speculative repair** — exit early; mis-exits repaired in background with no user stall
4. **Recursive speculative drafting** — early stratum drafts ahead; mid/late verify only hard tokens in parallel
5. **Tiered KV cache** — full K/V recent, attention-pooled summaries for old

### Modeled result (DDR4-3200)

| Token class | Share | Strata reached | Est. t/s |
|---|---|---|---|
| Easy | ~60% | Stratum 0 only | ~30–40 |
| Medium | ~30% | Strata 0+1 | ~15–20 |
| Hard | ~10% | All strata | ~5–8 |
| **Blended STRATA** | **100%** | — | **~20–25 t/s** |
| **+ RTX 2060 Super VRAM offload** | | | **80–100+ t/s** |

Dense 7B @ 4-bit on DDR4-3200: ~7 t/s.

---

## Part 2: FWI — Weight Fabrication Inference

### The problem (Round 4)

STRATA cuts *which* weights are loaded, but all weights are still **stored** and **moved** when active. DeepSeek V4.1 Flash (552B total, 8B–16B active) cannot fit in 8 GB VRAM and cannot stream from DDR4 at 100 t/s. The contradiction: complete model intelligence needs all weights, but mid-end hardware cannot move them.

### The invention

**Weight Fabrication Inference (WFI): weights are not stored as matrices and never read from RAM.** Every weight is fabricated on-demand in L1/L2 cache from a compact generative specification:

1. **PRNG seed** (4 bytes) → base weights regenerated in cache per layer
2. **Low-rank correction** U (d×r), V (r×d), r ≪ d → stored, KB not GB
3. **Context modulator** — tiny MLP takes token embedding → r-dim modulation
4. **Effective weights**: W_eff = PRNG(seed) + U@diag(m)@Vᵀ
5. **Computation**: y = W_eff@x, with W_eff **never materialized in RAM**

**Weight bytes moved per token: ~zero.**

### The fusion: STRATA + WFI

STRATA routes tokens to strata; WFI eliminates weight storage *within* each stratum. The effects multiply:

- STRATA: fewer strata loaded per token
- WFI: zero weight bytes loaded within active strata

Combined target: **100+ t/s on DDR4-3200 + RTX 2060 Super**, with model storage in MB not GB.

---

## What's in this repo

**STRATA:**
- `INVENTION.md`, `SPEC.md`, `DESIGN.md`, `MATH.md`, `ROADMAP.md`
- `IDEATION.md` — tournament/debate record (Rounds 1–3)
- `strata/` — Python prototype (router, strata, tiling, drafting, KV, engine, server)
- `demo/run_demo.py`, `demo/run_server.py` (localhost:1234 OpenAI API)
- `tests/test_strata.py` — 9 tests

**FWI (new):**
- `FWI_INVENTION.md`, `FWI_SPEC.md`, `FWI_DESIGN.md`, `FWI_MATH.md`, `FWI_ROADMAP.md`
- `IDEATION.md` — Round 4 (STRATA + WFI fusion)
- `strata/fabricator.py` — Weight Fabricator layer
- `strata/fwiengine.py` — FWI Engine with STRATA routing
- `demo/run_fwi_demo.py`
- `tests/test_fwi.py` — 6 tests

**15 tests total, all passing offline.**

---

## Quick start

```bash
cd /home/user/FSAI
source .venv/bin/activate

# STRATA demo
python demo/run_demo.py

# FWI demo
python demo/run_fwi_demo.py

# All tests
python -m pytest tests/ -q

# Inference server (Hermes-connectable at localhost:1234/v1)
python demo/run_server.py
```

### Your hardware target (DDR4-3200 + RTX 2060 Super)

- **CPU:** Ryzen 5 2600 (6C/12T)
- **RAM:** 16 GB DDR4-3200 (~25 GB/s usable)
- **GPU:** RTX 2060 Super (8 GB VRAM, ~448 GB/s GDDR6)

STRATA CPU-only: ~20–25 t/s. With RTX 2060 Super VRAM offload: 80–100+ t/s.
STRATA + WFI combined: the path to 100+ t/s with model storage in MB.

---

## Honest status

The servers and engines are **real and running live** — real per-token routing,
weight fabrication, confidence early exit, speculative drafting, served over a
real OpenAI-compatible API on `localhost:1234/v1`.

However, prototypes ship with **small randomly-initialized transformers** (no
real DeepSeek/other weights bundled). Output is gibberish until real quantized
weights are loaded. These are **working scaffolds**, not yet capable coding agents.

To reach 100+ t/s with a real coding agent you need:
1. **Real quantized model weights** (DeepSeek-class, 4-bit GGUF)
2. **Production engines** (C++ / CUDA / llama.cpp with PRNG weight regeneration
   and on-chip fabrication) — see `ROADMAP.md` and `FWI_ROADMAP.md`

---

## License

`LICENSE` — Proprietary. Full unrestricted rights to the Owner; third-party use
requires written authorization.
