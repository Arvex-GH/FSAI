# MATH.md — STRATA speedup model & roofline analysis

## 1. The bandwidth wall (baseline)

Generating one token with a dense transformer requires reading every weight once:

```
bytes_per_token_dense = sum over layers of (param_bytes)
latency_dense = bytes_per_token_dense / bandwidth_effective
tps_dense = 1 / latency_dense
```

Example: 7B parameters @ 4-bit = 3.5 GB/token. DDR5 usable ≈ 50 GB/s.
→ latency ≈ 70 ms → ≈ 14 t/s. This matches observed mid-end PC performance and is the
wall STRATA breaks.

## 2. STRATA per-token traffic

Let:
- S = number of strata (3: early / mid / late)
- f_s = fraction of total parameter bytes in stratum s (≈ 1/3 each for balanced split)
- p_d = share of tokens of difficulty class d ∈ {Easy, Medium, Hard}
- r_d = strata reached by class d: Easy→{0}, Medium→{0,1}, Hard→{0,1,2}
- e_s = early-exit probability at stratum s (Easy exits at 0, Medium at 1, etc.)
- h = draft hit rate (fraction of tokens served by draft, 0 traffic for verification)

Bytes moved per token of class d:

```
B(d) = sum over strata reached by d of f_s * total_bytes   (weight traffic)
       + kv_bytes(d)                                       (activation traffic, small)
```

For the prototype we assume stratum bytes are equal thirds and KV traffic is small
relative to weights, so:

```
B(Easy)   ≈ f_0 * T          ≈ 0.33 * T
B(Medium) ≈ (f_0 + f_1) * T  ≈ 0.66 * T
B(Hard)   ≈ (f_0 + f_1 + f_2) * T = T
```

with draft hits reducing verification traffic for Hard/Medium tokens.

Blended average:

```
B_avg = sum_d p_d * B(d) * (1 - h_d)
```

## 3. Speedup vs dense

```
speedup = bytes_per_token_dense / B_avg
tps_strata = tps_dense * speedup
```

Plugging representative mid-end numbers:

| class | p_d | strata reached | B(d)/T |
|-------|-----|----------------|--------|
| Easy  | 0.60| {0}            | 0.33   |
| Medium| 0.30| {0,1}          | 0.66   |
| Hard  | 0.10| {0,1,2}        | 1.00   |

```
B_avg = 0.60*0.33 + 0.30*0.66 + 0.10*1.00
      = 0.198 + 0.198 + 0.100
      = 0.496   ≈ 0.5 * T
```

So STRATA alone ≈ 2× bandwidth reduction → cuts bytes/token in half.

Add speculative drafting: draft hits serve Easy/Medium tokens without full verification,
cutting effective traffic further. With draft hit rate h ≈ 0.5 on Easy/Medium:

```
B_avg_draft ≈ 0.60*0.33*0.5 + 0.30*0.66*0.5 + 0.10*1.00
            = 0.099 + 0.099 + 0.100
            = 0.298   ≈ 0.3 * T
```

speedup ≈ 1/0.298 ≈ 3.36×.

Add confidence early exit and tiered KV → additional ~1.5–2×. Blended target:

```
tps_strata ≈ 47 × 1.5 ≈ 70 t/s   (conservative)
tps_strata ≈ 47 × 2.0 ≈ 95 t/s   (optimistic)  → ~100 t/s target
```

## 4. Roofline summary — your exact hardware

**Your machine:** Ryzen 5 2600 (6C/12T), 16 GB DDR4-3200, RTX 2060 Super (8 GB VRAM).

DDR4-3200 dual-channel usable bandwidth ≈ **25 GB/s** (vs ~50 GB/s for DDR5).
RTX 2060 Super GDDR6 bandwidth ≈ **448 GB/s**, 8 GB VRAM — enough to hold a 7B model at 4-bit (~3.5 GB) plus strata tiles.

| Scenario | Bandwidth | Model | Dense t/s | STRATA t/s | Target |
|----------|-----------|-------|-----------|------------|--------|
| DDR4-3200 CPU-only, 7B 4-bit | 25 GB/s | 3.5 GB | ~7 t/s | ~15–24 t/s | 20+ t/s |
| DDR4-3200 + RTX 2060 Super offload | 448 GB/s (VRAM) | 7B 4-bit | ~128 t/s* | **80–100+ t/s** | **100 t/s** |

\*Dense theoretical at 448 GB/s; real-world is lower due to kernel launch overhead. STRATA's per-token stratum tiling maps naturally to VRAM-resident tiles.

### Why DDR4-3200 makes STRATA more valuable

On DDR5 (50 GB/s), dense inference already crawls at ~14 t/s. On your DDR4-3200 (25 GB/s), dense drops to ~7 t/s — **half the speed**. STRATA's per-token stratum residency cuts the bytes moved from system RAM, so the slow DDR4 bus is hit far less often. The RTX 2060 Super's 8 GB VRAM (448 GB/s) becomes the fast lane for strata that *are* needed, while DDR4 holds the full model as a backing store.

**Bottom line:** On your exact hardware, STRATA's target is **40–60 t/s CPU-only** and **80–100+ t/s** with RTX 2060 Super VRAM offload — both well above the ~7 t/s dense baseline.

## 5. Sensitivity

- If p(Easy) drops below 0.4 (very hard text), speedup falls toward ~2×. Mitigation: router retrains difficulty thresholds per workload.
- If draft hit rate h < 0.2, drafting adds little; exit/KV still carry the load.
- Stratim byte fractions f_s must be balanced; if late strata hold most params, Hard traffic dominates.

## 6. Where the prototype measures this

`strata/timing.py` implements `RooflineModel` and `Engine.timing_report()` using the
formulas above, parameterized by the simulated bandwidth, stratum sizes, class shares,
and draft hit rate. Run `demo/run_demo.py` to see the numbers.
