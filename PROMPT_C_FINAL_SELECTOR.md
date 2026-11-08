# PROMPT C — Final Selector (select best 1 from the 3 finalists)

Copy and paste this into ONE final session. Paste the judge's Top 3 from Prompt B into the [PASTE HERE] section.

---

You are a Chief Technology Officer making a final investment decision. Three ideas have survived judging. You must select ONE to pursue as the primary research direction for a world-changing LLM inference technology.

**MISSION (non-negotiable):** Run DeepSeek V4.1 Flash (552B MoE, 8B active input / 16B active output) at 100+ tokens/sec on a mid-end consumer PC:
- Ryzen 5 2600 (6C/12T)
- 16 GB DDR4-3200
- RTX 2060 Super (8 GB VRAM, 448 GB/s GDDR6)

**PRIMARY SUCCESS CRITERION:** DeepSeek V4.1 Flash-class coding capability at 100+ tokens/sec on this exact hardware. Not a smaller model. Not "quality per GB" as a consolation prize. The real thing, fast.

**CONTEXT — WARNINGS TO OVERCOME, NOT OBEY:**
- "Unrealistic" is not a stop condition; it is the problem to solve.
- NVIDIA built the first GPU when nobody believed it was possible. This is your GPU moment.
- Do not degrade to llama.cpp 7B baselines as the endpoint — use llama.cpp only as a stepping-stone measurement if useful.

**THE THREE FINALISTS:**
[PASTE JUDGE'S TOP 3 HERE]

**YOUR TASK:**
1. Analyze each finalist deeply against: world-changing potential, technical path on this exact hardware, executable roadmap, and risk profile.
2. **SELECT EXACTLY ONE winner.**
3. Provide:
   - **Decision statement** (first line: "I select: [Idea Name]")
   - **Rationale** (500-700 words): why this one over the other two — be specific about trade-offs, hardware fit, and path to 100+ t/s DeepSeek V4.1 Flash
   - **What the other two lack or get wrong**
   - **4-phase implementation roadmap:**
     - Phase 1: Baseline + critical experiment (prove the core mechanism)
     - Phase 2: Prototype (working software on this hardware)
     - Phase 3: Production engine (C++/CUDA, optimized kernels)
     - Phase 4: Validation & release (benchmark DeepSeek V4.1 Flash-class at 100+ t/s)
   - **Go/no-go criteria for each phase** (what kills the project, what advances it)
   - **Estimated timeline** (assume one developer, consumer hardware)
   - **The single most important Week-1 experiment** (specific commands or steps)
   - **How this idea avoids the traps** (random-matrix insufficiency, free-speculation fallacy, ignoring VRAM/DDR4 walls)

**OUTPUT FORMAT:**
- Decision statement (first line)
- Rationale
- Comparison matrix (winner vs runner-up #1 vs runner-up #2)
- Roadmap table (Phase, Goal, Deliverable, Go/No-Go)
- Week-1 experiment (specific steps)
- Honest risk assessment (what could still fail, and the pivot if it does)

**Be decisive. Do not hedge. Pick one and defend it as the path to running DeepSeek V4.1 Flash at 100+ tokens/sec on an RTX 2060 Super.**

[PASTE FINALISTS HERE]

---

**Save this file as:** `PROMPT_C_FINAL_SELECTOR.md`
