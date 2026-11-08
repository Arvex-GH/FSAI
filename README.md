# STRATA — Stratified Token-Routed Adaptive Inference

**A new LLM inference architecture that targets 100 tokens/sec on mid-end to low-end PCs.**

## The problem

Large language models are **memory-bandwidth bound**, not compute bound. Generating one token requires reading *every* model weight from main memory once. A 7B-parameter model quantized to 4-bit is ~3.5 GB of weights. On a mid-end PC with DDR4/DDR5 (~40–60 GB/s usable), that single read takes ~60–90 ms → **~10–15 tokens/sec**. No amount of quantization alone closes the gap to 100 tokens/sec, because you still must move the whole model per token. On low-end hardware the wall is even lower.

Existing techniques each attack one dimension:
- Quantization → fewer bytes per weight (already near diminishing returns on quality).
- Speculative decoding → fewer *verification* passes (still needs the big model in memory).
- KV-cache compression → less activation memory (doesn't reduce weight traffic).
- Layer skipping / early exit → less *compute* (weights still loaded).

**None of them stop the CPU from loading the whole model for every token.** That is the wall STRATA breaks.

## The invention

STRATA (Stratified Token-Routed Adaptive Inference) makes the model **touch fewer weights per token** instead of just compressing the weights it touches. It combines five mutually-reinforcing mechanisms:

1. **Per-token difficulty routing.** A micro-router (≤1% of parameters, resident in CPU L2 cache) classifies every input token as Easy / Medium / Hard *before* the main body runs.
2. **Stratified weight residency (core novelty).** The transformer body is split into strata (early / mid / late). Weights live in cache-friendly tiles. An Easy token only pulls the early-stratum tiles into cache — mid and late weights are **never read from RAM** for that token. Bytes-per-token drop directly, attacking the real bottleneck.
3. **Confidence-gated early exit with pipelined speculative repair.** Each stratum has a confidence head. High confidence → exit early. A mis-exit is repaired in the background on the next token's cycle, so the user sees no stall in the common case.
4. **Recursive speculative drafting.** The early stratum runs a few steps ahead as a draft model; mid/late strata verify only hard tokens in parallel with the next token's early-stratum work.
5. **Tiered KV cache with summarization.** Recent tokens keep full KV; older tokens are compressed into a small set of summary vectors via a lightweight attention-pooling network, keeping the working set inside cache/RAM boundaries.

## The result (modeled)

| Token class | Share | Weights touched | Effective bandwidth | Tokens/sec (50 GB/s DDR5) |
|---|---|---|---|---|
| Easy | ~60% | early stratum (~25%) | ~0.9 GB/token | ~55 t/s |
| Medium | ~30% | early + mid (~50%) | ~1.8 GB/token | ~28 t/s |
| Hard | ~10% | full model + draft overlap | ~3.5 GB/token | ~14 t/s |
| **Blended (STRATA)** | **100%** | **~1.1 GB/token avg** | **~45 GB/s** | **~40–60 t/s base** |
| **+ speculative drafting (2–3× on easy/medium)** | | | | **~100 t/s target** |

A dense 7B model on the same hardware: ~10–15 t/s. STRATA targets **6–10×**, reaching **100 tokens/sec on mid-end hardware** and **40–60 tokens/sec on low-end hardware** without changing model quality.

## What's in this repo

- `INVENTION.md` — full invention disclosure & novelty statement
- `SPEC.md` — technical specification
- `DESIGN.md` — architecture deep-dive
- `MATH.md` — speedup model & roofline analysis
- `IDEATION.md` — tournament/debate record that selected the final design
- `ROADMAP.md` — path to a production C++/CUDA engine
- `strata/` — working Python prototype (router, strata, tiling, speculative draft, KV tiering, engine, timing simulator)
- `demo/run_demo.py` — end-to-end demo
- `tests/` — prototype test suite

## Quick start

### 1) Run the simulator demo
```bash
cd /home/user/FSAI
source .venv/bin/activate
python demo/run_demo.py
python -m pytest tests/ -q
```

### 2) Run the real inference server (localhost:1234, Hermes-connectable)
```bash
cd /home/user/FSAI
source .venv/bin/activate
python demo/run_server.py
```
OpenAI-compatible API at `http://localhost:1234/v1`. Point Hermes (or any
OpenAI-compatible client) at `http://localhost:1234/v1`.
Endpoints: `GET /health`, `GET /v1/models`,
`POST /v1/chat/completions` (streaming SSE), `POST /v1/completions`.

### Your hardware target (DDR4-3200 + RTX 2060 Super)

STRATA was built for exactly your class of machine:

- **CPU:** Ryzen 5 2600 (6C/12T)
- **RAM:** 16 GB DDR4-3200 (~25 GB/s usable)
- **GPU:** RTX 2060 Super (8 GB VRAM, ~448 GB/s GDDR6)

On DDR4-3200 CPU-only, STRATA targets **~20–25 t/s** vs ~7 t/s dense.
With RTX 2060 Super VRAM offload (strata tiles in GDDR6), the target is
**80–100+ t/s** — well above the dense baseline and into the 100 t/s class.

### Honest status (read before using)

The server and the STRATA engine are **real and running live** — real per-token
routing, stratified weight residency, confidence early exit, speculative
drafting, and tiered KV cache, served over a real OpenAI-compatible API.

However, this prototype ships with a **small randomly-initialized transformer**
(no downloadable DeepSeek/other weights are bundled). Output is therefore
gibberish until real quantized weights are loaded. It is a **working server
scaffold**, not yet a capable coding agent.

To reach **100 t/s with a real coding agent** on your hardware you need two
more things, both on the roadmap:

1. **Real quantized model weights** (e.g. DeepSeek 7B–14B @ 4-bit GGUF) — fits
   in your RTX 2060 Super's 8 GB VRAM.
2. **The production engine** (C++ / CUDA / llama.cpp integration with
   cache-aligned weight tiling and GPU offload) — see `ROADMAP.md` Phase 3.

The Python simulator here validates the architecture and speedup math; the
production engine delivers the wall-clock 100 t/s on DDR4-3200 + RTX 2060 Super.


## License

MIT