# DESIGN.md — STRATA Architecture Deep-Dive

## 1. The central insight

Existing LLM inference treats the model as a monolith: every token, easy or hard,
triggers a read of *all* parameters from DRAM. On consumer DDR4/DDR5 (40–60 GB/s
usable) a 7B 4-bit model (~3.5 GB) needs ~60–90 ms per token → ~10–15 t/s.

STRATA's insight: **tokens are not equally hard.** Most tokens in natural language are
highly predictable ( Easy ), a medium fraction need the mid body, and only a small
fraction need the full model. By routing per-token and keeping unneeded weights out of
the memory traffic, STRATA attacks bytes-per-token — the actual bottleneck — instead of
just compressing the bytes (quantization, already near diminishing returns).

## 2. Subsystem design

### 2.1 MicroRouter (L2-resident)
A tiny classifier (input embedding → hidden → 3 logits) with ≤1% of total parameters.
It runs *before* the transformer body on every token and emits `difficulty ∈ {0,1,2}`.
Because it is small and fixed-shape, it stays resident in CPU L2 and costs ~microseconds.

### 2.2 Stratified weight residency (core novelty)
The N transformer layers are divided into S strata:
- Stratum 0: early layers (input + first ~1/3)
- Stratum 1: mid layers (~middle ~1/3)
- Stratum 2: late layers (last ~1/3 + output head)

Weights are stored in cache-aligned tiles (e.g. 256 KiB). A stratum is loaded into a
working buffer only when the current token batch needs it. An Easy token touches only
stratum 0 → mid and late weights are never read from RAM for that token.

Tiles not needed are evicted (LRU within stratum), keeping the working set inside L2/L3.

### 2.3 Confidence-gated early exit
Each stratum ends with a confidence head (small MLP → scalar [0,1]). If confidence ≥
τ_exit at stratum s, the token is emitted after stratum s and strata s+1..S are skipped
entirely (their weights never loaded). Confidence heads are trained with the base model
(or distilled) so high confidence correlates with correct next-token prediction.

Mis-exit risk: handled by speculative repair (§2.5).

### 2.4 Speculative drafting pipeline
While stratum 0 processes token t+1, a draft copy of stratum 0 runs ahead k steps to
propose tokens t+1..t+k. Mid/late strata verify only Hard tokens in parallel. Draft
hits are accepted in one clock; misses fall back to the normal path. This overlaps
latency and multiplies effective throughput on Easy/Medium tokens.

### 2.5 Pipelined speculative repair
If a token early-exited at stratum s but the confidence was in a "gray zone", a repair
job is queued: on the next token's cycle, strata s+1..S re-process the exited token in
the background. The user sees the early-exit token immediately (no stall); repair
corrects quality silently if needed. In the common case no repair is triggered.

### 2.6 Tiered KV cache
Full K/V for the last W tokens. Older tokens are compressed by a lightweight
attention-pooling network into C summary vectors per block, keeping the activation
working set inside cache/RAM boundaries for long contexts.

## 3. Control flow (per token)

```
1. MicroRouter classifies token → difficulty d
2. Load stratum tiles needed for class d (cache hit → no RAM traffic)
3. Run strata 0..reached(d); confidence head after each stratum
4. If confident at stratum s < S: emit, queue optional repair
5. Else continue to next stratum; Hard tokens run all strata
6. Draft engine runs k steps ahead in parallel (stratum 0 copy)
7. Update tiered KV cache; evict old tiles per LRU
```

## 4. Complexity

The design is intentionally "extremely complex" per the brief: five interacting
mechanisms (router, stratified residency, confidence exit, speculative draft/repair,
tiered KV), each with its own training, scheduling, and cache-management concerns.
Their effects multiply: fewer bytes/token × overlapped drafting × early exit.

## 5. Hardware assumptions (prototype target)
- Mid-end PC: 8–16 GB RAM, DDR4/DDR5 ~50 GB/s, 4–8 CPU cores, iGPU or CPU-only.
- Low-end PC: 4–8 GB RAM, DDR4 ~30–40 GB/s, 2–4 CPU cores.
- No H100, no 512 GB RAM, no datacenter networking.

## 6. Production engine (ROADMAP.md)
C++ / CUDA / TensorRT or llama.cpp integration with cache-aligned weight tiling,
async tile loading, and batched per-stratum execution. The Python prototype here
validates the algorithm and timing model.
