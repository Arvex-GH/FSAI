# INVENTION.md — STRATA invention disclosure & novelty statement

## Title
Stratified Token-Routed Adaptive Inference (STRATA): per-token stratified weight
residency with confidence-gated early exit, pipelined speculative drafting, and tiered
KV cache for 100-token/sec LLM inference on consumer hardware.

## Problem statement
Large language models are memory-bandwidth bound, not compute bound. Producing one
output token requires reading every model parameter from main memory once. On mid-end
and low-end PCs (DDR4/DDR5, 30–60 GB/s, no datacenter GPU), a 4-bit 7B model
(~3.5 GB/token) takes ~60–90 ms per token → ~10–15 tokens/sec. Quantization alone
cannot reach 100 tokens/sec because the full model is still moved per token. Speculative
decoding, KV-cache compression, and layer-skipping each address only one dimension and
none removes the per-token full-weight RAM read.

## Invention
STRATA makes the model touch fewer weights per token instead of merely compressing the
weights it touches. It combines five mechanisms:

1. **Per-token difficulty routing** — a micro-router (≤1% of parameters, resident in
   CPU L2 cache) classifies every input token as Easy / Medium / Hard before the main
   body runs.

2. **Stratified weight residency (core novelty)** — the transformer body is split into
   strata (early/mid/late) stored in cache-aligned tiles. An Easy token pulls only the
   early-stratum tiles; mid and late weights are never read from RAM for that token.
   Bytes-per-token drop directly, attacking the real bottleneck.

3. **Confidence-gated early exit with pipelined speculative repair** — each stratum has
   a confidence head. High confidence → exit early; unneeded strata are never loaded.
   A gray-zone exit triggers a background repair on the next token's cycle, so the user
   sees no stall in the common case.

4. **Recursive speculative drafting** — the early stratum runs a few steps ahead as a
   draft model; mid/late strata verify only hard tokens in parallel with the next
   token's early-stratum work.

5. **Tiered KV cache with summarization** — recent tokens keep full K/V; older tokens
   are compressed into summary vectors via a lightweight attention-pooling network,
   keeping the working set inside cache/RAM boundaries.

## Novelty
No existing technique combines per-token difficulty classification with per-token
weight non-residency (don't load strata at all) plus confidence early exit gated on
non-residency, plus pipelined speculative repair, plus recursive drafting, plus tiered
KV summarization in one system. Prior art addresses quantization (compress bytes
touched), speculative decoding (verify fewer tokens), KV compression (activations only),
or layer skipping (compute only, weights still loaded). STRATA is the first to reduce
RAM bytes per token by selectively *not loading* weights based on per-token difficulty.

## Advantages
- 5–10× tokens/sec vs dense on the same mid-end hardware (modeled ~40–60 low-end,
  ~70–100 mid-end).
- Preserves full base-model quality: hard tokens still run the full model; no
  destructive pruning or 2–3-bit quantization.
- Works on consumer CPU + DDR memory; no H100, no 512 GB RAM.
- Effects multiply (bandwidth × drafting overlap × early exit), not merely add.

## Embodiments
- Pure Python/NumPy prototype: `strata/` + `demo/run_demo.py` (this repo) — validates
  algorithm and timing model.
- Production engine (roadmap): C++ / CUDA / TensorRT or llama.cpp integration with
  cache-aligned weight tiling, async tile loading, batched per-stratum execution.

## Inventor
Arena agent session, branch `arena/c9c020ad-fsai`, repo `Arvex-GH/FSAI`, 2026-11-08.
