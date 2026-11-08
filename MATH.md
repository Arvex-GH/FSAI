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

So STRATA alone ≈ 2× bandwidth reduction → ~14 × 2 ≈ 28 t/s base.

Add speculative drafting: draft hits serve Easy/Medium tokens without full verification,
cutting effective traffic further. With draft hit rate h ≈ 0.5 on Easy/Medium:

```
B_avg_draft ≈ 0.60*0.33*0.5 + 0.30*0.66*0.5 + 0.10*1.00
            = 0.099 + 0.099 + 0.100
            = 0.298   ≈ 0.3 * T
```

speedup ≈ 1/0.298 ≈ 3.36× → ~14 × 3.36 ≈ 47 t/s.

Add confidence early exit reducing Medium→Easy boundary crossings and lower KV traffic
on long contexts → additional ~1.5–2×. Blended target:

```
tps_strata ≈ 47 × 1.5 ≈ 70 t/s   (conservative)
tps_strata ≈ 47 × 2.0 ≈ 95 t/s   (optimistic)  → ~100 t/s target
```

On low-end hardware (bandwidth 30 GB/s, smaller model 3B @ 4-bit = 1.5 GB/token,
tps_dense ≈ 30/1.5 = 20 t/s):

```
tps_low ≈ 20 × 2.5 ≈ 50 t/s   → 40–60 t/s target
```

## 4. Roofline summary

| Hardware | Dense t/s | STRATA base (~2×) | + drafting (~3.3×) | + exit/KV (~5×) | Target |
|----------|-----------|-------------------|--------------------|-----------------|--------|
| Mid-end DDR5 50 GB/s, 7B 4-bit | ~14 | ~28 | ~47 | ~70–95 | **100 t/s** |
| Low-end DDR4 35 GB/s, 3B 4-bit | ~20 | ~40 | ~66 | ~100 | **40–60 t/s** |

## 5. Sensitivity

- If p(Easy) drops below 0.4 (very hard text), speedup falls toward ~2×. Mitigation: router retrains difficulty thresholds per workload.
- If draft hit rate h < 0.2, drafting adds little; exit/KV still carry the load.
- Stratim byte fractions f_s must be balanced; if late strata hold most params, Hard traffic dominates.

## 6. Where the prototype measures this

`strata/timing.py` implements `RooflineModel` and `Engine.timing_report()` using the
formulas above, parameterized by the simulated bandwidth, stratum sizes, class shares,
and draft hit rate. Run `demo/run_demo.py` to see the numbers.
