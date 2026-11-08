"""FWI demo — Weight Fabrication Inference on DDR4-3200 hardware target.

Run:
    cd /home/user/FSAI
    source .venv/bin/activate
    python demo/run_fwi_demo.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from strata.fwiengine import FWIEngine, FWIConfig


def main() -> None:
    print("=" * 60)
    print("FWI — Weight Fabrication Inference")
    print("Prototype demo (pure Python + NumPy simulator)")
    print("Hardware target: DDR4-3200 (~25 GB/s) + RTX 2060 Super (8 GB VRAM)")
    print("=" * 60)

    cfg = FWIConfig(
        vocab_size=256,
        dim=64,
        n_heads=4,
        n_layers=12,
        strata=("early", "mid", "late"),
        rank=8,
        modulator_hidden=32,
        router_hidden=32,
        easy_share=0.60,
        medium_share=0.30,
        hard_share=0.10,
        bandwidth_gb_s=25.0,
    )

    eng = FWIEngine(cfg, seed=42,
                    hardware_name="DDR4-3200 + RTX 2060 Super")
    eng.build()

    print(f"\nStored fabricator specs: {eng.stored_bytes() / 1e3:.1f} KB")
    print(f"Dense equivalent:        {eng.dense_equivalent_bytes() / 1e6:.2f} MB")
    print(f"Storage compression:     {eng.dense_equivalent_bytes() / eng.stored_bytes():.0f}x")

    prompt = [1, 2, 3, 4, 5]
    print(f"\nPrompt ids: {prompt}")
    print(f"Generating 64 new tokens via weight fabrication ...")
    generated = eng.generate(prompt_ids=prompt, max_new_tokens=64,
                             temperature=1.0, top_k=0,
                             repetition_penalty=1.2)
    print(f"Generated ids: {generated[:16]} ... (len={len(generated)})")

    print("\n" + eng.bandwidth_report())

    print("\n=== Key insight: weight bytes per token ≈ 0 ===")
    print("Weights are fabricated in L1 cache from PRNG + low-rank + modulator.")
    print("STRATA routing + WFI fabrication = multiplicative bandwidth reduction.")
    print("\nDemo complete. See FWI_INVENTION.md, FWI_SPEC.md, FWI_DESIGN.md, FWI_MATH.md.")


if __name__ == "__main__":
    main()
