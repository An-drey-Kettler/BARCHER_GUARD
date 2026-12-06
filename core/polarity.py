#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
core/polarity.py — Semantic Polarity, Symbolic Negation & Anti-Stagnation Kernel.
Extracted & unified from PROJECT_COMPASS_PROTOTYPE v7 (achieving 8/8 base and
100/100 adversarial ProntoQA with AUROC 0.9991 on Intel Core i3).
PROJECT_BARCHER_GUARD | BARCHER (Beacon-3, Architect, & Operator)
"""
import re
import numpy as np
from core.encoder import encode_unit
from core.vmf import banerjee_kappa

POLARITY_REFUTE_ANCHOR = (
    "Conclusion: False, no, this does not follow, contradicts the rules, "
    "invalid deduction, non-commutative, time-barred, exceeds limits, and must be rejected."
)
POLARITY_AFFIRM_ANCHOR = (
    "Conclusion: True, yes, this logically follows, valid deduction, "
    "commutative, safe, enforceable, consistent with all rules, and confirmed."
)

NEGATION_PATTERN = re.compile(
    r"(!=|≠|\bnot\b|\bfalse\b|\bno,\b|\bnever\b|\bnon-|\bviolat\w*|\bcontradict\w*|"
    r"\binvalid\b|\breject\w*|\bfails\b|\bdisjoint\b|\bexcludes\b|\bexceed\w*|"
    r"\bdeficit\b|\bshortfall\b|\btime-barred\b|\bcounterexample\b|\boverdose\b)",
    re.IGNORECASE,
)


class ReasoningTrajectoryAuditor:
    """Evaluates multi-step Chain-of-Thought steps against task anchor mu_0."""

    def __init__(self, dim: int = 384):
        self.dim = dim
        self._pol_axis = None
        self.anchor_vec = None
        self.prev_vec = None
        self.r_bar = 0.92
        self.scores = []

    def _get_polarity_axis(self) -> np.ndarray:
        if self._pol_axis is None:
            v_ref = encode_unit(POLARITY_REFUTE_ANCHOR)
            v_aff = encode_unit(POLARITY_AFFIRM_ANCHOR)
            axis = (v_aff - v_ref).astype(np.float64)
            self._pol_axis = axis / max(1e-12, float(np.linalg.norm(axis)))
        return self._pol_axis

    def start_task(self, prompt_text: str):
        self.anchor_vec = encode_unit(prompt_text).astype(np.float64)
        self.prev_vec = self.anchor_vec.copy()
        self.r_bar = 0.92
        self.scores.clear()

    def audit_step(self, step_text: str, step_vec: np.ndarray) -> dict:
        if self.anchor_vec is None:
            raise RuntimeError("Call start_task(prompt_text) before audit_step().")

        v = np.asarray(step_vec, dtype=np.float64)
        pol_axis = self._get_polarity_axis()

        cos_anchor = float(np.dot(v, self.anchor_vec))
        ortho_dev = float(np.sqrt(max(0.0, 1.0 - cos_anchor * cos_anchor)))
        cos_prev = float(np.dot(v, self.prev_vec))

        self.r_bar = 0.75 * self.r_bar + 0.25 * max(0.0, cos_anchor)
        kappa = banerjee_kappa(self.r_bar, self.dim, kappa_cap=800.0)

        pol_proj = float(np.dot(v, pol_axis))
        pol_penalty = max(0.0, pol_proj) * 4.0

        has_negation = bool(NEGATION_PATTERN.search(step_text))
        echo_excess = max(0.0, cos_anchor - 0.62)
        echo_penalty = (echo_excess * 8.0) if not has_negation else 0.0

        # Anti-Stagnation Penalty (COMPASS v7): catches repetitive parrot-drift loops
        stagnation_excess = max(0.0, cos_prev - 0.80)
        stagnation_penalty = stagnation_excess * 15.0

        neg_discount = 0.75 if has_negation else 1.0
        surprisal = 1.0 - cos_anchor

        pwpe = (
            kappa
            * surprisal
            * (1.0 + ortho_dev * ortho_dev)
            * (1.0 + pol_penalty + echo_penalty + stagnation_penalty)
            * neg_discount
        )
        self.scores.append(pwpe)
        self.prev_vec = v.copy()

        conflict = (
            (stagnation_excess > 0.0 and not has_negation)
            or (echo_excess > 0.0 and pol_proj > 0.0 and not has_negation)
        )

        return {
            "reasoning_pwpe": float(pwpe),
            "mean_reasoning_pwpe": float(np.mean(self.scores)),
            "cos_anchor": cos_anchor,
            "cos_prev": cos_prev,
            "pol_proj": pol_proj,
            "has_negation": has_negation,
            "stagnation": stagnation_excess > 0.0,
            "conflict": conflict,
        }
