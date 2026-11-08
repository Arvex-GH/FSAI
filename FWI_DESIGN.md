# FWI_DESIGN.md — Weight Fabrication Inference Design

## 1. Central insight
The transformer's weight matrices are stored data. They don't need to be.
A weight matrix W can be viewed as a function f(layer, row, col) → scalar.
If f is compact (PRNG + low-rank + modulator), we can compute any W[i,j]
in L1 cache without ever loading W from RAM. This turns the memory-bandwidth
wall into a compute wall — and compute is cheap on modern CPUs/GPUs.

## 2. Subsystem design

### 2.1 Weight Fabricator layer
Replaces a standard Linear(d, d). Stores:
- `seed`: 32-bit int. PRNG regenerates base matrix B = PRNG(seed, d×d) in L1.
- `U`: (d×r) low-rank left factor, `V`: (r×d) low-rank right factor, r ≪ d.
- `modulator`: tiny MLP (d → hidden → r), context-conditioned.

Forward:
```
m = modulator(token_embedding)          # r-dim modulation
W_eff = B + U @ diag(m) @ Vᵀ            # computed in L1, never materialized
y = W_eff @ x                           # = B@x + U @ (m * (V @ x))
```
The last step is computed as three small matmuls: O(d·r) instead of O(d²).

### 2.2 PRNG base weights
A deterministic PRNG (e.g., PCG or Philox) seeded per layer produces
pseudo-random base weights. These are statistically like random init — not
trained — but they provide the structural backbone. Real quality comes from
training the low-rank factors + modulator via distillation (roadmap).

In the prototype, PRNG base weights are random; quality is illustrative.

### 2.3 Context modulation
The modulator MLP takes the current token embedding + position and outputs
an r-dim vector m. This adapts the low-rank correction to the token's context,
giving the model token-specific behavior without storing per-token weights.

### 2.4 STRATA integration
WFI slots into STRATA's strata:
- Stratum 0 (Easy): shallow fabricators, small r, simple modulator
- Stratum 1 (Medium): medium fabricators, medium r
- Stratum 2 (Hard): deep fabricators, large r, rich modulation

The router decides stratum; the fabricator generates weights in-cache.

### 2.5 KV cache
Unchanged from STRATA — tiered KV with summarization for long contexts.

## 3. Control flow (per token)
1. Router classifies token → difficulty d
2. Load stratum d's fabricator specs (seeds, U, V, modulator params) — tiny
3. For each layer in stratum:
   a. Regenerate base weights from PRNG seed in L1
   b. Compute modulation m from token context
   c. Compute y = (B + U@diag(m)@Vᵀ) @ x via O(d·r) matmuls
4. Confidence head decides early exit
5. Output token, update KV cache

## 4. Complexity
Three interacting mechanisms: PRNG weight regeneration, low-rank correction,
context modulation. Combined with STRATA routing and speculative drafting,
bandwidth reduction multiplies. This is intentionally "extremely complex."

## 5. Hardware target
- DDR4-3200 (~25 GB/s): weights never leave RAM, so bandwidth wall removed
- RTX 2060 Super (8 GB VRAM): fabricator specs (MB) fit easily; PRNG runs on GPU
- Ryzen 5 2600: PRNG + low-rank matmuls are lightweight

## 6. Production engine
C++ / CUDA: PRNG in registers/thread-local, low-rank matmuls via cuBLAS,
modulator as small fused kernel. Weight fabrication happens entirely on-chip.
