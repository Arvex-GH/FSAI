# FWI_MATH.md — Weight Fabrication speedup model

## 1. Dense baseline
bytes_per_token_dense = total_param_bytes
tps_dense = bandwidth / total_param_bytes

Example: 7B @ 4-bit = 3.5 GB/token, DDR4-3200 25 GB/s → ~7 t/s.

## 2. WFI per-token traffic
A Weight Fabricator layer stores:
- seed: 4 bytes
- U: d×r×4 bytes, V: r×d×4 bytes → 8·d·r bytes
- modulator: tiny MLP, ~d×hidden + hidden×r bytes

Per token, loaded from RAM:
- seed: 4 bytes (once per layer)
- U, V: 8·d·r bytes (once per layer, shared across tokens if resident)
- modulator params: ~d×hidden bytes (once per layer)
- activations x: d×4 bytes
- KV cache: small

Critically: **the base matrix B (d²×4 bytes) is never loaded.** It is
regenerated in L1 from the seed.

For a layer with d=4096, r=64:
- Stored W: 4096² × 4 = 67 MB
- WFI stored: seed (4 B) + U+V (8×4096×64 ≈ 2 MB) + modulator (~16 KB)
- Bandwidth saved: ~67 MB per layer per token

For 32 layers: ~2.1 GB saved per token — essentially the entire model.

## 3. Speedup vs dense
```
bytes_per_token_wfi ≈ activations + modulator + seed + U,V (resident)
                    ≈ O(d) per layer, not O(d²)
speedup = bytes_per_token_dense / bytes_per_token_wfi
```

Layer count L, dim d, rank r:
- Dense per layer: d²×4 bytes
- WFI per layer: 8·d·r + d×4 + overhead bytes

```
speedup_per_layer ≈ d²×4 / (8·d·r + d×4)
                  ≈ d / (2·r + 1)
```

For d=4096, r=64: speedup ≈ 4096 / 129 ≈ **31× per layer**.

Blended across strata (STRATA routing):
- Easy tokens use stratum 0 (1/3 layers) → ~31× on 1/3 of work
- Medium use strata 0+1 → ~31× on 2/3 of work  
- Hard use all → ~31× on all work

Blended speedup ≈ 20–30× on weight bandwidth.

## 4. Combined with STRATA
STRATA reduces strata loaded; WFI eliminates weight loading within loaded strata.

```
total_speedup ≈ strata_speedup × wfi_speedup
              ≈ 3.36 × 25 ≈ 84×
```

Dense ~7 t/s on DDR4-3200 → ~588 t/s theoretical. Even at 10% efficiency,
that's ~58 t/s. With RTX 2060 Super GPU offload (PRNG + matmuls on GPU),
**100+ t/s is achievable**.

## 5. Sensitivity
- Rank r: higher r = better quality, lower speedup. r=16–64 is the sweet spot.
- PRNG quality: base weights must be diverse; PCG64 or Philox recommended.
- Modulator capacity: too small = poor context adaptation; too large = bandwidth.
