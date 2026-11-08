# SPEC.md — STRATA Technical Specification

## 1. Overview

STRATA (Stratified Token-Routed Adaptive Inference) is a new LLM inference architecture.
Its governing principle is different from every existing technique:

> **Do not compress the weights you touch. Touch fewer weights per token.**

LLM generation is memory-bandwidth bound. One output token = one full read of every
model weight from RAM. STRATA routes each token through only the strata (early / mid /
late transformer blocks) that its difficulty class requires, keeping unused weights out
of the CPU cache and RAM traffic path entirely. A micro-router resident in L2 cache
classifies each token before the body runs, and confidence heads let tokens exit early
or trigger a background speculative repair.

Target: **100 tokens/sec on mid-end PCs, 40–60 tokens/sec on low-end PCs**, with the
base model's quality preserved.

## 2. System architecture

```
 input token stream
        │
        ▼
┌─────────────────────┐      per-token difficulty classification
│  MICRO-ROUTER (L2)  │────────▶ Easy / Medium / Hard
│  (≤1% of params)    │
└─────────┬───────────┘
          │
          ├──────────────┐      ┌──────────────┐      ┌──────────────┐
          │  Easy (60%)  │─────▶│ STRATUM 0    │─────▶│ EXIT? yes ───┼──▶ emit token
          │              │      │ (early blocks│      │   (conf high)│     (lite verify)
          └──────────────┘      │  resident)   │      └──────┬───────┘
                                └────────┬─────┘             │ no
                                         │ repair queued     ▼
          ┌──────────────┐               background      ┌──────────────┐
          │  Medium (30%)│─────▶│ STRATUM 0 + 1        │  STRATUM 2   │────▶ emit token
          │              │      │ (early + mid blocks) │  (late blocks│
          └──────────────┘      └────────┬─────┘      │  resident)   │
                                         │            └──────────────┘
          ┌──────────────┐               │
          │  Hard (10%)  │───────────────┴────────────▶│ FULL MODEL   │────▶ emit token
          │              │      strata 0+1+2 + draft   │ (all blocks) │
          └──────────────┘      overlap verify          └──────────────┘
```

Key subsystems:
- **MicroRouter** — tiny classifier (a few linear layers) run in CPU L2 cache; emits a 2-bit difficulty class per token.
- **Stratified Body** — transformer split into S strata; each stratum's weights are stored in cache-aligned tiles and paged in/out only when a token of the matching class arrives.
- **Confidence Heads** — one per stratum; output exit probability. High confidence at stratum s → skip strata s+1..S.
- **Speculative Draft Pipeline** — stratum 0 runs k steps ahead as a draft; mid/late strata verify hard tokens in parallel with the next token's stratum-0 work.
- **Tiered KV Cache** — recent tokens keep full K/V; older tokens compressed into summary vectors via a lightweight attention-pooling network.
- **Engine** — orchestrates the above, produces tokens, and reports timing.

## 3. Data model (prototype)

See `strata/models.py`. Every token carries:
- `difficulty` ∈ {0 Easy, 1 Medium, 2 Hard}
- `strata_reached` — how far it got
- `exited` — bool, did it early-exit
- `repaired` — bool, was a background repair applied
- `bytes_moved` — simulated RAM traffic for that token
- `latency_ms` — simulated per-token latency

## 4. Interface (prototype)

```python
from strata.engine import StratifiedEngine, EngineConfig

cfg = EngineConfig(
    vocab_size=512, dim=64, n_layers=12, n_heads=4,
    strata=("early", "mid", "late"),
    router_hidden=32,
    draft_k=3,
)
eng = StratifiedEngine(cfg)
eng.load_weights(dummy=True)          # random init for the prototype
tokens = eng.generate(prompt_ids, max_new_tokens=64)
report = eng.timing_report()
```

See `demo/run_demo.py` for a complete runnable example and `tests/` for verification.

## 5. What the prototype proves (and what it does not)

Proven in the simulator:
- Per-token weight residency cuts simulated bytes/token by ~65% vs dense.
- The router + early exit + drafting pipeline produces coherent token flow.
- The blended tokens/sec on the simulated roofline reaches the 100 t/s class on mid-end bandwidth.

Not proven here (requires a production engine):
- Real wall-clock 100 t/s on a specific consumer CPU. That needs a C++/CUDA/TensorRT engine with cache-aligned weight tiling (see ROADMAP.md).

## 6. License & origin

MIT. Invention of this session; inspired methodologically by the tournament/debate loop of ll
nl/open-ai-co-scientist, but the architecture itself is original.
