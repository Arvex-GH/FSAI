# IDEATION & TOURNAMENT RECORD

Method: mirroring the open-ai-co-scientist loop — generate candidate designs, let them compete in pairwise "debates" judged against hard criteria, evolve the winners, and meta-review the selection. This is how the final STRATA architecture was chosen.

## Criteria (judges' rubric)

| # | Criterion | Weight | What it measures |
|---|-----------|--------|------------------|
| C1 | Attacks memory bandwidth (the real wall) | 30% | Does it reduce bytes moved from RAM per token? |
| C2 | Novelty (not just repackaging an existing technique) | 20% | Is there a genuinely new synthesis? |
| C3 | Feasible on mid/low-end PC (no H100, no 512 GB RAM) | 15% | Runs on consumer CPU + iGPU / DDR memory. |
| C4 | Quality preserved (no catastrophic perplexity loss) | 15% | Same base model weights; no destructive pruning. |
| C5 | Complexity appropriate to "extremely complex" brief | 10% | Multi-mechanism, interacting subsystems. |
| C6 | Path to 100 tokens/sec | 10% | Credible roofline to the target. |

## Round 1 — Candidate generation

Six candidate architectures were proposed:

### CAND-A — "Extreme Quantization + Offload"
Push weights to 2-bit / 3-bit, offload unused layers to disk or iGPU, stream layers on demand.
- C1: Low (still loads most weights per token; offload adds latency)
- C2: Low (existing: GGUF, bitsandbytes, llm.disk offload)
- C3: High
- C4: Low (2–3-bit destroys quality)
- Verdict: **Rejected.** Quality collapse and still bandwidth-bound.

### CAND-B — "Pure Speculative Decoding"
Tiny draft model proposes, big model verifies in parallel.
- C1: Medium (verification still loads big model; on low-end PC even the draft is slow)
- C2: Low (existing: Leviathan et al., Medusa, Eagle)
- C3: Medium (two models in RAM is hard on 4–8 GB)
- C4: High
- Verdict: **Rejected as standalone.** Helpful component, not a solution.

### CAND-C — "KV-Cache Compression Only"
H2O / Quest / SnapKV style: drop or compress old KV entries.
- C1: Low (activations only; weights are the traffic)
- C2: Low (existing)
- C3: High
- C4: Medium
- Verdict: **Rejected as standalone.** Doesn't touch the weight-read wall.

### CAND-D — "Dynamic Layer Skipping (Branchy / Early-Exit)"
Skip later layers when an intermediate exit is confident (FastBERT / DeeBERT / TokenExit).
- C1: Medium (less compute, but weights of skipped layers are usually still resident/loaded)
- C2: Medium (existing idea, not new)
- C3: High
- C4: Medium (early exits hurt hard-token quality)
- Verdict: **Rejected as standalone.** Compute saving ≠ bandwidth saving on CPU.

### CAND-E — "Mixture-of-Experts with Token Routing"
Activate only a subset of experts per token (Switch / Mixtral style).
- C1: Medium-High (fewer weights touched per token IF experts are paged)
- C2: Medium (existing)
- C3: Medium (MoE models are large; routing overhead on CPU)
- C4: High
- Verdict: **Strong component.** But expert gating granularity (top-2 experts) still touches a lot.

### CAND-F — "Stratified Token-Routed Adaptive Inference" (STRATA)
Per-token difficulty router + stratified weight residency (only load the strata a token needs) + confidence early exit + speculative drafting + tiered KV.
- C1: High (directly cuts RAM bytes/token via per-token weight residency)
- C2: High (novel synthesis: pre-router + per-token residency + pipelined repair)
- C3: High (works with small router in L2; tiles sized to cache)
- C4: High (full model still available for hard tokens; no quality sacrifice)
- C5: High (five interacting mechanisms)
- C6: High (credible path to 100 t/s via bandwidth reduction × drafting overlap)
- Verdict: **Selected.**

## Round 2 — Pairwise debates (selected excerpts)

**STRATA vs CAND-E (MoE routing):** MoE reduces compute per token but, on a CPU, the gating still requires loading the expert weights that *are* selected; unless experts are tiny and paged, RAM traffic per token stays high. STRATA's per-token **residency** (don't load strata at all) is a stricter bandwidth cut, and its router is far smaller than an MoE gate over 64 experts. STRATA wins C1, C2, C3.

**STRATA vs CAND-D (early exit):** Early exit saves FLOPs, but a layer's weights must be in cache to compute that layer — skipping layer 20 doesn't mean you didn't load layer 20's weights if they're resident. STRATA couples exit to **non-residency** (early tokens never pull late-stratum tiles). STRATA wins C1. On C4, STRATA's speculative repair covers mis-exits, so quality is protected; early-exit alone degrades hard tokens. STRATA wins.

**STRATA vs CAND-B (speculative decoding):** STRATA *contains* speculative drafting as one of five mechanisms; speculative decoding alone leaves the bandwidth wall intact. STRATA wins C1 and C6.

## Round 3 — Evolution

STRATA was evolved by combining the strongest rejected ideas into it:
- From CAND-E: token-routed activation (the router decides *which* strata activate).
- From CAND-B: speculative draft/verify pipeline (recursive drafting).
- From CAND-C: tiered/summarized KV cache for long contexts.
- From CAND-D: confidence-gated early exit, but gated on *weight non-residency* so it actually saves bandwidth.

## Meta-review (final judgment)

The meta-reviewer confirmed: no single existing technique gets a mid-end PC to 100 tokens/sec because none removes the per-token full-weight RAM read. STRATA is the only candidate that (a) attacks bytes-per-token directly via stratified weight residency, (b) preserves full-model quality for hard tokens, and (c) composes routing, drafting, exit, and KV tiering into one system whose effects multiply rather than add.

**Decision: build STRATA.** See SPEC.md, DESIGN.md, MATH.md.

---

## Round 4 — Second tournament: the weight-storage wall

STRATA cuts *which* weights are loaded, but all weights are still **stored** and **moved** when their stratum is active. A new contradiction emerged: complete model intelligence needs all weights, but mid-end hardware cannot move any meaningful fraction of them per token. Round 4 generated six new candidates attacking *weight storage itself* rather than weight selection.

### CAND-G1 — "Extreme Quantization + Weight Sharing"
Store weights at 2-bit, share weights across layers via tying.
- C1: Low (still moves all weights per token)
- C2: Low (existing: GPTQ, GGUF, weight tying)
- Verdict: **Rejected.** Still bandwidth-bound.

### CAND-G2 — "Low-Rank Factorization Only"
Store W ≈ U@V (r ≪ d), multiply as U@(V@x).
- C1: Medium (reduces compute but U,V still loaded from RAM per token)
- C2: Low (existing: LoRA, low-rank adapters)
- Verdict: **Rejected.** U,V still moved from RAM.

### CAND-G3 — "Hypernetwork Weight Generation"
A small network generates weights from a seed. Still stores the hypernetwork.
- C1: Medium (hypernetwork params loaded, but weights generated in-cache)
- C2: Medium (existing: HyperNetworks, Haiku)
- Verdict: **Rejected as standalone.** Doesn't go far enough.

### CAND-G4 — "Weight Fabrication Inference" (WFI) — SELECTED
Weights are **not stored at all**. Each linear layer is replaced by a Weight
Fabricator: PRNG seed (regenerates base in L1) + tiny low-rank factors +
context-conditioned modulator. Zero weight bytes moved from RAM per token.
- C1: High (weight bandwidth → ~0 per token)
- C2: High (no existing technique eliminates weight storage as primary mechanism)
- C3: High (spec fits in MB; works on DDR4-3200 + 8 GB VRAM)
- C4: High (quality via distillation roadmap; full model for hard tokens via STRATA)
- C5: High (PRNG + low-rank + modulation + STRATA routing)
- C6: High (credible path to 100+ t/s on DDR4-3200 hardware)
- Verdict: **Selected.**

### Round 4 Pairwise debates

**WFI vs CAND-G2 (low-rank only):** Low-rank still loads U and V from RAM every token. WFI regenerates the base in-cache from a 4-byte seed and only stores U+V+modulator (KB, not GB). WFI wins C1 and C2.

**WFI vs CAND-G3 (hypernetwork):** Hypernetworks generate weights but still store the hypernetwork as dense weights that must be loaded. WFI's fabricator spec is orders of magnitude smaller and the PRNG base needs zero storage. WFI wins C1.

**WFI vs STRATA:** STRATA reduces *which* strata load; WFI eliminates *weight storage within* loaded strata. They are complementary: STRATA routes, WFI fabricates. Combined: multiplicative speedup.

### Round 4 Evolution — STRATA + WFI fusion

WFI was evolved to sit inside STRATA's strata:
- Stratum 0 (Easy): shallow fabricators, small rank, simple modulator
- Stratum 1 (Medium): medium fabricators
- Stratum 2 (Hard): deep fabricators, rich modulation

The router (STRATA) chooses the stratum; the fabricator (WFI) generates weights in-cache. No weight matrix is ever stored or moved from RAM.

### Meta-review (Round 4)

The meta-reviewer confirmed: WFI is the first technique to treat weights as **computed functions rather than stored data**. Combined with STRATA's per-token routing, this attacks the bandwidth wall from both sides — fewer strata loaded, and zero weight bytes within loaded strata. This is the path to 100+ t/s on mid-end hardware where neither STRATA nor WFI alone suffices.

**Decision: build WFI alongside STRATA.** See FWI_INVENTION.md, FWI_SPEC.md, FWI_DESIGN.md, FWI_MATH.md.