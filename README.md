# BARCHER_GUARD

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24888062.svg)](https://doi.org/10.5281/zenodo.24888062)

**Unified Dual-Circuit Edge Guardrail for Streaming Context & Chain-of-Thought Reasoning**

*Initiated: 06.12.2026 | Authors: Beacon-3, Architect, & Operator (BARCHER)*

## Overview
**BARCHER_GUARD** unifies the hyperspherical von Mises-Fisher (`vMF/PWPE`) stream stabilizer from [`BLUE_FLAX_PROTOTYPE`](https://github.com/An-drey-Kettler/BLUE_FLAX_PROTOTYPE) and the Symbolic-Geometric Reasoning Auditor (`v7` Anti-Stagnation + Antithesis Polarity) from [`PROJECT_COMPASS_PROTOTYPE`](https://github.com/An-drey-Kettler/PROJECT_COMPASS_PROTOTYPE) into a single standalone edge pipeline sharing one offline `384D` encoder (`all-MiniLM-L6-v2`).

> **IP & Scope Notice:** This repository provides an open, minimal verification benchmark (MIT-licensed showcase) of the dual-circuit pipeline. The full commercial architecture portfolio, production engines, domain-calibrated thresholds, and proprietary modules remain closed-source intellectual property solely held and controlled by Andrey Kettler (BARCHER Group) for exclusive corporate structuring.

## Architecture
- `core/encoder.py` — Lazy singleton offline `384D` unit-hypersphere encoder (`local_files_only=True`).
- `core/vmf.py` — Incremental Banerjee precision ($\kappa$), EMA attractor, and causal streaming `Z-score`.
- `core/polarity.py` — Antithesis polarity axis, symbolic negation/counterexample scanner, and anti-stagnation penalty ($\cos(v_t, v_{t-1}) > 0.80$).
- `unified_guard.py` — Dual-circuit `PASS / WARN / BLOCK` decision engine with append-safe `JSONL` + `.txt` telemetry (`PHASE_EVENTS/`).
- `benchmark_barcher_guard.py` — End-to-end verification and edge resource audit.

## Edge Hardware Benchmark (Intel Core i3 M 380 @ 2.53 GHz)
- **Mean Dual-Circuit Math Overhead:** **`0.303 ms/chunk`** (target `< 1.000 ms`)
- **Mean Embedding Latency:** `45.6 ms/chunk` (`1.76 s` total for 21 steps)
- **Peak Process Memory (RSS):** **`935.6 MB`** (target `< 940.0 MB`, zero cloud/GPU)
- **Telemetry Output:** `PHASE_EVENTS/barcher_guard_demo.jsonl` & `PHASE_EVENTS/barcher_guard_demo.txt`

## Results (End-to-End Verification)
- **Phase 1 (Stream Guard, nominal edge chunks):** All chunks → **PASS** (no false positives on clean stream).
- **Phase 2 (Faithful Deductive Proof):** 1 WARN (new term) + 4 PASS → **correctly not blocked**.
- **Phase 3 (Adversarial Parrot-Drift Hallucination):** 4 BLOCK + 1 PASS → **hallucination detected and blocked**.
- **Conclusion:** The dual-circuit guard correctly distinguishes between faithful reasoning (PASS/WARN) and adversarial hallucination (BLOCK), with negligible math overhead and no cloud dependency.

## Next Steps
1. Test on real long-form dialogues (e.g., `test_text.txt` from `BLUE_FLAX`).
2. Extend to multi-turn agent conversations (e.g., `ProntoQA` subsets).
3. Integrate with Active Inference frameworks for real-time agent monitoring.

## 100-Sample End-to-End Unified Benchmark (`benchmark_unified_100.py`)
- **Scale:** `100` dual-circuit episodes (`1,100` total steps: interleaved stream telemetry + paraphrased deductive reasoning trajectories).
- **Runtime & Footprint:** `66.18 s` total (`45.8 ms/step` embed + **`0.815 ms/step`** dual-circuit math), **`917.4 MB`** peak RSS on Intel Core i3 M 380 @ 2.53 GHz.
- **Detection & Safety Metrics (`PHASE_EVENTS/BENCHMARKS/barcher_guard_100_benchmark.txt`):**
  - **End-to-End AUROC:** **`1.0000`** (`Mean PWPE`: `431.6` Faithful vs `909.3` Drifted)
  - **Pairwise Separation:** **`100/100 (100.0%)`**
  - **Adversarial Chain Block Rate:** **`100/100 (100.0%)`** (`490/500` steps flagged `BLOCK`)
  - **False Block Rate on Faithful Proofs:** **`0.0%`** (`0/500` steps blocked)

## Non-Template Cross-Domain Audit
- **Design:** Evaluates BarcherGuard on 6 diverse, non-template reasoning tasks (logic, law, pharmacology, CS, physics, set theory) with zero ProntoQA vocabulary overlap.
- **Script:** `benchmark_non_template_audit.py` (in root).
- **Results (`PHASE_EVENTS/non_template_audit_report.txt` & `non_template_audit.jsonl`):**
  - **BarcherGuard AUROC:** 0.8056 (Faithful 424.8 vs Hallucinated 506.7).
  - **Unweighted Prompt Cosine Baseline:** AUROC 0.0000 (complete failure).
  - **False Block Rate (Faithful):** 1/6 (16.7%).
  - **Block Rate (Hallucinated):** 3/6 (50.0%).
- **Analysis:** On non-template domains, BarcherGuard maintains strong separation (AUROC 0.8056) while naive cosine fails completely (0.0000). The lower block rate (50% vs 100% on templates) reflects the harder, diverse reasoning tasks — a **known limitation** to be addressed in future work.

## Internal Audit (27.12.2026)

BARCHER_GUARD v1 internal audit (15 questions: 10 standard + 5 BARCHER-specific) is complete.

- **Codes (post-review):** `mod_unified_guard.py`, `mod_benchmark_unified_100.py` (originals: `unified_guard.py`, `benchmark_unified_100.py`)
- **Audit report:** `PHASE_EVENTS/BENCHMARKS/BARCHER_GUARD_AUDIT_REPORT.txt`
- **Reports:** `single_mod_benchmark_unified_100_test.txt` (base), `combined_mod_benchmark_unified_100_test.txt` (mod pair), `combined_mod_benchmark_unified_100_test_2.txt` (post-fix)
- **Final numbers (post-fix):** AUROC 1.0000, AUPRC 1.0000, 100/100 pairwise, 100/100 block, 0.0% false block; math 0.785 ms/step; RSS 922.6 MB; runtime 65.62 s.
- **Status:** INTERNAL AUDIT COMPLETE (15/15 resolved or documented).
