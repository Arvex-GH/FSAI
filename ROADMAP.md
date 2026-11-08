# ROADMAP.md — Path to a production STRATA engine

## Phase 1 — Prototype (this repo)
- Python + NumPy simulator of router, strata, tiling, confidence exit, speculative
  draft/repair, tiered KV.
- Timing/roofline model (`strata/timing.py`) predicting tokens/sec vs hardware.
- Demo (`demo/run_demo.py`) and test suite (`tests/`).
- Goal: validate the algorithm and the speedup math.

## Phase 2 — Training recipes
- Train/distill the micro-router difficulty classifier on a labeled token-difficulty
  corpus (per-token loss of the base model).
- Train confidence heads per stratum (calibrated to next-token correctness).
- Train the tiered-KV attention-pooling summarization network.
- Fine-tune the base model if needed so early-exit strata remain accurate.

## Phase 3 — Production engine (C++ / CUDA / TensorRT / llama.cpp)
- Cache-aligned weight tiles (e.g. 256 KiB) per stratum; async tile load from
  system RAM into CPU L2/L3, and from VRAM into GPU compute units.
- **RTX 2060 Super offload path:** 8 GB VRAM holds hot strata (early/mid) as
  GDDR6 tiles (~448 GB/s), while DDR4-3200 holds the full model as backing
  store (~25 GB/s). Easy tokens run entirely in VRAM; hard tokens stream late
  strata from DDR4 only when needed.
- Per-stratum execution engine with batch scheduling across difficulty classes.
- Speculative draft/verify pipeline running on separate CPU cores or GPU compute
  units (CUDA kernels on the 2060 Super).
- Tiered KV cache with eviction and summarization.
- Integration with llama.cpp / ggml as a backend option.

## Phase 4 — Optimization & tuning
- Auto-tune exit thresholds τ_exit per model and hardware.
- Auto-tune stratum boundaries and tile sizes to L2/L3 cache capacity.
- Router latency budget: must stay in the microsecond range; if it exceeds, shrink
  the router or fuse it into the first stratum's first layer.

## Phase 5 — Validation & release
- Benchmark on representative mid-end (8–16 GB RAM, DDR5, 6-core CPU) and low-end
  (4–8 GB RAM, DDR4, 2–4 core CPU) machines.
- Target: ≥100 tokens/sec mid-end, ≥40–60 tokens/sec low-end on a 7B-class 4-bit
  model, with perplexity within ~2% of the dense baseline.
- Open-source release with conversion scripts from GGUF/HF formats.

## Success criteria
- 100 tokens/sec on mid-end PC without changing model quality.
- 40–60 tokens/sec on low-end PC.
- Full model quality preserved for hard tokens (no destructive quantization).
- Works entirely on consumer CPU + DDR memory.
