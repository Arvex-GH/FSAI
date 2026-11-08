"""End-to-end STRATA demo.

Run:
    cd /home/user/FSAI
    source .venv/bin/activate
    python demo/run_demo.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from strata.engine import StratifiedEngine, EngineConfig
from strata.timing import RooflineModel, Hardware, ModelSpec, Workload


def main() -> None:
    # A low/mid-end PC config: 4-bit model, DDR5 bandwidth.
    cfg = EngineConfig(
        vocab_size=256,
        dim=64,
        n_heads=4,
        n_layers=12,
        strata=("early", "mid", "late"),
        tile_rows=32,
        tile_cols=32,
        cache_budget_bytes=128 * 1024,
        router_hidden=32,
        draft_k=3,
        easy_share=0.60,
        medium_share=0.30,
        hard_share=0.10,
        bandwidth_gb_s=25.0,     # DDR4-3200 dual-channel usable (~25 GB/s)
    )

    print("=" * 60)
    print("STRATA — Stratified Token-Routed Adaptive Inference")
    print("Prototype demo (pure Python + NumPy simulator)")
    print("=" * 60)

    eng = StratifiedEngine(cfg, seed=42, hardware_name="mid-end DDR5 50 GB/s")
    eng.load_weights(dummy=True)

    prompt = [1, 2, 3, 4, 5]
    print(f"\nPrompt ids: {prompt}")
    print(f"Generating {64} new tokens ...")
    generated = eng.generate(prompt_ids=prompt, max_new_tokens=64, temperature=1.0)
    print(f"Generated ids: {generated[:16]} ... (len={len(generated)})")

    print("\n" + eng.timing_report())

    # Roofline comparison across hardware classes.
    print("\n=== Roofline across hardware ===")
    total_bytes = sum(s.n_param_bytes() for s in eng.strata) + eng.embed.nbytes + eng.output_head.nbytes
    third = 1.0 / len(eng.strata)
    model = ModelSpec(name="7B@4bit", total_param_bytes=total_bytes,
                      stratum_fractions=(third, third, third))

    for name, bw in (("low-end DDR4 35 GB/s", 35.0),
                     ("mid-end DDR5 50 GB/s", 50.0),
                     ("high-end DDR5 90 GB/s", 90.0)):
        hw = Hardware(name=name, bandwidth_gb_s=bw)
        wl = Workload(class_shares=(0.60, 0.30, 0.10))
        r = RooflineModel(hw, model, wl).evaluate()
        print(f"  {name:26s} dense={r.tps_dense:6.1f} t/s  "
              f"strata={r.tps_strata:6.1f} t/s  speedup={r.speedup:.2f}x")

    print("\nDemo complete. See INVENTION.md, SPEC.md, DESIGN.md, MATH.md.")


if __name__ == "__main__":
    main()
