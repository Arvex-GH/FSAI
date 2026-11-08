# FWI_ROADMAP.md — Weight Fabrication Inference Path to Production

## Phase 1 — Prototype (this repo)
- Python + NumPy Weight Fabricator layer (PRNG base + low-rank + modulator)
- FWI Engine combining STRATA router + fabricated strata
- Bandwidth / speedup model (`FWI_MATH.md`)
- Demo (`demo/run_fwi_demo.py`) and tests (`tests/test_fwi.py`)
- Goal: validate algorithm and speedup math

## Phase 2 — Training recipe
- Distill a frontier model (e.g. DeepSeek) into fabricator parameters:
  - PRNG seeds per layer (fixed, random)
  - Low-rank factors U, V per layer (trained via distillation)
  - Modulator MLPs per layer (trained via distillation)
- Train modulator to adapt low-rank correction to token context
- Quality target: within ~15% perplexity of stored-weight baseline

## Phase 3 — Production engine (C++ / CUDA)
- PRNG (PCG64 / Philox) in registers, per-thread weight regeneration
- Low-rank matmuls via cuBLAS on RTX 2060 Super CUDA cores
- Fused modulator kernel (tiny MLP, runs in GPU shared memory)
- Weight fabrication entirely on-chip; zero weight bytes from VRAM
- STRATA routing + WFI fabrication combined
- llama.cpp / ggml integration option

## Phase 4 — Optimization & tuning
- Auto-tune rank r per stratum and hardware
- Auto-tune modulator capacity
- PRNG regeneration latency budget (must be < matmul time)
- Mixed-rank: Easy strata low r, Hard strata high r

## Phase 5 — Validation & release
- Benchmark on DDR4-3200 + RTX 2060 Super (Ryzen 5 2600, 16 GB RAM)
- Target: ≥100 t/s on a DeepSeek-class distilled model
- Quality: coding competency within usable range of frontier baseline
- Open-source release with conversion tools

## Success criteria
- 100+ tokens/sec on mid-end PC (DDR4-3200 + RTX 2060 Super)
- Model storage: MB not GB (fabricator params only)
- Quality: usable autonomous coding agent
- Works with STRATA routing for multiplicative speedup
