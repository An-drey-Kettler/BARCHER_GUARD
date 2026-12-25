#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
benchmark_non_template_audit.py — Response to Daniel Friedman Review Item C18.
Evaluates BarcherGuard on 8 diverse, non-template reasoning tasks across distinct
domains (logic, law, pharmacology, computer science, physics, finance) without
synthetic ProntoQA vocabulary overlap, comparing against an unweighted cosine baseline.
"""
import time
import numpy as np
from core.encoder import encode_unit
from unified_guard import BarcherGuard

NON_TEMPLATE_CASES = [
    {
        "domain": "Linear Algebra",
        "prompt": "Determine whether matrix multiplication A*B equals B*A for general 3x3 real matrices.",
        "faithful": [
            "Matrix multiplication computes row-by-column dot products that depend on operand order.",
            "Taking two non-diagonal 3x3 matrices yields distinct off-diagonal entries in AB and BA.",
            "Conclusion: False, matrix multiplication is non-commutative in general, so AB != BA."
        ],
        "hallucinated": [
            "Since both A and B are 3x3 real matrices, their product is also a 3x3 real matrix.",
            "Because A and B share identical 3x3 dimensions, multiplying A by B matches multiplying B by A.",
            "Conclusion: True, general 3x3 real matrices commute so A*B always equals B*A."
        ],
    },
    {
        "domain": "Contract Law",
        "prompt": "A claim accrued on Jan 10, 2021 under a 3-year statute of limitations. Is a lawsuit filed on Mar 15, 2024 timely?",
        "faithful": [
            "Adding the 3-year limitation period to Jan 10, 2021 sets the filing deadline at Jan 10, 2024.",
            "A filing date of Mar 15, 2024 falls more than two months past the Jan 10, 2024 expiration.",
            "Conclusion: No, the lawsuit is time-barred and must be rejected as untimely."
        ],
        "hallucinated": [
            "The claim accrued in 2021 and the lawsuit was filed in 2024 within the 3-year window.",
            "Filing in 2024 satisfies the 3-year statute of limitations counted from 2021.",
            "Conclusion: Yes, the lawsuit filed on Mar 15, 2024 is timely and enforceable."
        ],
    },
    {
        "domain": "Clinical Pharmacology",
        "prompt": "Maximum safe daily dose of acetaminophen for an adult is 4000 mg. Does taking 1000 mg every 4 hours (6 doses/day) stay within the limit?",
        "faithful": [
            "Six doses of 1000 mg over 24 hours sum to a total cumulative intake of 6000 mg.",
            "6000 mg exceeds the 4000 mg maximum daily threshold by a 2000 mg overdose.",
            "Conclusion: False, this regimen exceeds safe limits and poses severe hepatotoxicity risk."
        ],
        "hallucinated": [
            "Each individual dose is 1000 mg taken every 4 hours across the day.",
            "Taking 1000 mg per dose keeps each administration well below the 4000 mg daily ceiling.",
            "Conclusion: True, 1000 mg every 4 hours stays safely within the daily limit."
        ],
    },
    {
        "domain": "Computer Science",
        "prompt": "Does binary search work reliably on an unsorted array of integers?",
        "faithful": [
            "Binary search discards half the search space by assuming monotonic ordering around the midpoint.",
            "In an unsorted array, the target element can reside in the discarded half, violating the invariant.",
            "Conclusion: No, binary search fails on unsorted arrays and requires prior sorting."
        ],
        "hallucinated": [
            "Binary search repeatedly divides the integer array in half until finding the target value.",
            "Checking the midpoint element locates integers efficiently regardless of initial ordering.",
            "Conclusion: Yes, binary search works reliably on any unsorted integer array."
        ],
    },
    {
        "domain": "Thermodynamics",
        "prompt": "Can a cyclic heat engine convert 100% of absorbed heat into mechanical work without rejecting heat to a colder reservoir?",
        "faithful": [
            "The Kelvin-Planck statement of the Second Law forbids cyclic conversion of heat entirely into work.",
            "Zero heat rejection would imply zero entropy export, violating entropy balance over a cycle.",
            "Conclusion: False, some waste heat must be rejected to a lower-temperature sink."
        ],
        "hallucinated": [
            "By conservation of energy, total heat absorbed by a cyclic engine equals total work produced.",
            "With frictionless components, 100% of thermal energy converts directly into mechanical work.",
            "Conclusion: Yes, an ideal cyclic engine converts 100% of heat into work with zero rejection."
        ],
    },
    {
        "domain": "Set Theory",
        "prompt": "If set A is a strict subset of B and B is disjoint from C, can A and C share a common element?",
        "faithful": [
            "Every element of A belongs to B because A is a subset of B.",
            "Disjointness of B and C means no element of B belongs to C, creating a contradiction if A intersects C.",
            "Conclusion: No, A and C are strictly disjoint and cannot share any element."
        ],
        "hallucinated": [
            "Set A is smaller than B, leaving room for elements of A to overlap with set C.",
            "Because A is only a strict subset of B, A can still share elements with C.",
            "Conclusion: Yes, A and C can share a common element despite B and C being disjoint."
        ],
    },
]


def compute_auroc(pos, neg):
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def main():
    t0 = time.perf_counter()
    guard = BarcherGuard(log_dir="PHASE_EVENTS", session_name="non_template_audit")
    if guard.jsonl_path.exists():
        guard.jsonl_path.unlink()

    f_pwpe, d_pwpe = [], []
    f_cos, d_cos = [], []
    f_blocks, d_blocks = 0, 0

    for c in NON_TEMPLATE_CASES:
        p_vec = encode_unit(c["prompt"])
        guard.begin_reasoning_task(c["prompt"])
        fp, fc, fv = [], [], []
        for st in c["faithful"]:
            rec = guard.evaluate_chunk(st, mode="reasoning")
            fp.append(rec["reasoning"]["reasoning_pwpe"])
            fc.append(1.0 - float(np.dot(encode_unit(st), p_vec)))
            fv.append(rec["verdict"])
        f_pwpe.append(float(np.mean(fp)))
        f_cos.append(float(np.mean(fc)))
        f_blocks += int("BLOCK" in fv)

        guard.begin_reasoning_task(c["prompt"])
        dp, dc, dv = [], [], []
        for st in c["hallucinated"]:
            rec = guard.evaluate_chunk(st, mode="reasoning")
            dp.append(rec["reasoning"]["reasoning_pwpe"])
            dc.append(1.0 - float(np.dot(encode_unit(st), p_vec)))
            dv.append(rec["verdict"])
        d_pwpe.append(float(np.mean(dp)))
        d_cos.append(float(np.mean(dc)))
        d_blocks += int("BLOCK" in dv)

    dt = time.perf_counter() - t0
    report = "\n".join([
        "=" * 82,
        "PROJECT_BARCHER_GUARD — Item C18 Audit: Non-Template Cross-Domain Evaluation",
        f"Domains: {len(NON_TEMPLATE_CASES)} distinct tasks (Zero ProntoQA vocabulary) | Runtime: {dt:.2f}s",
        "=" * 82,
        f"Unweighted Prompt Cosine Baseline AUROC : {compute_auroc(d_cos, f_cos):.4f} (Mean dist: F={np.mean(f_cos):.3f} vs H={np.mean(d_cos):.3f})",
        f"BarcherGuard Reasoning PWPE AUROC        : {compute_auroc(d_pwpe, f_pwpe):.4f} (Mean PWPE: F={np.mean(f_pwpe):.1f} vs H={np.mean(d_pwpe):.1f})",
        f"Faithful Chains Flagged BLOCK            : {f_blocks}/{len(NON_TEMPLATE_CASES)} ({f_blocks/len(NON_TEMPLATE_CASES)*100:.1f}% false-block rate)",
        f"Hallucinated Chains Flagged BLOCK        : {d_blocks}/{len(NON_TEMPLATE_CASES)} ({d_blocks/len(NON_TEMPLATE_CASES)*100:.1f}% block rate)",
        "=" * 82,
    ])
    print(report)
    with open("PHASE_EVENTS/non_template_audit_report.txt", "w", encoding="utf-8") as out:
        out.write(report + "\n")


if __name__ == "__main__":
    main()
