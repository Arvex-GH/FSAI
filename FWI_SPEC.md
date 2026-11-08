# FWI_SPEC.md — Weight Fabrication Inference Technical Specification

## 1. Overview
WFI replaces stored weight matrices with on-demand weight fabrication. Each
linear layer becomes a Weight Fabricator that synthesizes its weights in L1/L2
cache from a PRNG seed, low-rank factors, and a context-conditioned modulator.
No weight bytes are moved from RAM during inference.

## 2. Architecture

```
 input token
     │
     ▼
┌─────────────────┐     per-token difficulty (STRATA router)
│ STRATA ROUTER   │────────▶ Easy / Medium / Hard
└────────┬────────┘
         │
         ├──────────────┐     ┌──────────────────┐
         │   Easy (60%) │────▶│ STRATUM 0 FAB    │──▶ emit token
         │              │     │ (shallow fab)    │
         └──────────────┘     └────────┬─────────┘
                                      │
         ┌──────────────┐              │
         │  Medium (30%)│─────────────▶│ STRATUM 1 FAB │──▶ emit token
         │              │     │ (mid fab)│
         └──────────────┘     └────────┬─────────┘
                                      │
         ┌──────────────┐              │
         │   Hard (10%) │─────────────▶│ STRATUM 2 FAB │──▶ emit token
         │              │     │ (deep fab)│
         └──────────────┘     └──────────────────┘
```

Each Stratum Fab contains Weight Fabricator layers:
```
 Weight Fabricator Layer:
 ┌─────────────────────────────────────┐
 │  Input: x (d-dim), token_context    │
 │                                     │
 │  1. PRNG(seed) → base W in L1       │  (4 bytes, regenerated)
 │  2. context → modulator MLP → m     │  (r-dim, tiny)
 │  3. W_eff = base + U @ diag(m) @ Vᵀ│  (low-rank, in L1)
 │  4. y = W_eff @ x                   │  (O(d·r), in L1)
 │                                     │
 │  Output: y (d-dim)                  │
 └─────────────────────────────────────┘
         │
         ▼
   Zero weight bytes moved from RAM
```

## 3. Data model
- `FabricatorConfig`: seed, rank r, modulator hidden size, stratum_id
- `WeightFabricator`: PRNG base + low-rank factors + modulator MLP
- `FabricatedStratum`: collection of fabricator layers
- `FWIEngine`: orchestrates router + strata + generation

## 4. Interface
```python
from strata.fabricator import WeightFabricator, FabricatorConfig
from strata.fwiengine import FWIEngine, FWIConfig

cfg = FWIConfig(vocab_size=512, dim=64, n_layers=12, rank=8,
                strata=("early","mid","late"), bandwidth_gb_s=25.0)
eng = FWIEngine(cfg, seed=42)
eng.build()
tokens = eng.generate(prompt_ids, max_new_tokens=64)
report = eng.bandwidth_report()
```

## 5. What the prototype proves
- Weight fabrication produces coherent token flow.
- Per-token weight bandwidth approaches zero.
- Combined with STRATA routing, bandwidth reduction multiplies.
- Simulated roofline reaches 100+ t/s on DDR4-3200 + RTX 2060 Super class.

## 6. What the prototype does not prove
- Real wall-clock 100 t/s with frontier weights (needs C++/CUDA production).
- Quality parity with a stored-weight frontier model (needs training recipe).
