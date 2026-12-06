#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
core/vmf.py — Incremental von Mises-Fisher (vMF) Active Inference Kernel.
Extracted & unified from BLUE_FLAX_PROTOTYPE v4 (Banerjee kappa, EMA attractor,
causal rolling Z-score, and Precision-Weighted Prediction Error).
PROJECT_BARCHER_GUARD | BARCHER (Beacon-3, Architect, & Operator)
"""
from collections import deque
import numpy as np


def banerjee_kappa(r_bar: float, dim: int = 384, kappa_cap: float = 800.0) -> float:
    """Estimate vMF concentration parameter kappa on S^{d-1}."""
    r = float(np.clip(r_bar, 1e-6, 1.0 - 1e-6))
    kappa = (r * (dim - r * r)) / max(1e-6, 1.0 - r * r)
    return float(min(kappa, kappa_cap))


class IncrementalVMFTracker:
    """Streaming vMF state tracker with zero look-ahead leakage."""

    def __init__(self, dim: int = 384, alpha: float = 0.15, window: int = 500, kappa_cap: float = 800.0):
        self.dim = dim
        self.alpha = alpha
        self.kappa_cap = kappa_cap
        self.mu = None
        self.pwpe_history = deque(maxlen=window)
        self.kappa_history = deque(maxlen=window)

    def reset(self, anchor_vec: np.ndarray = None):
        self.mu = None if anchor_vec is None else anchor_vec.astype(np.float64).copy()
        self.pwpe_history.clear()
        self.kappa_history.clear()

    def step(self, vec: np.ndarray) -> dict:
        v = np.asarray(vec, dtype=np.float64)
        if self.mu is None:
            self.mu = v.copy()
            kappa0 = banerjee_kappa(0.92, self.dim, self.kappa_cap)
            self.kappa_history.append(kappa0)
            return {
                "drift": 0.0,
                "kappa": kappa0,
                "kappa_ratio": 1.0,
                "pwpe": 0.0,
                "z_score": 0.0,
            }

        mu_norm = float(np.linalg.norm(self.mu))
        mu_unit = self.mu / max(1e-12, mu_norm)
        r_bar = min(1.0, mu_norm)

        drift = max(0.0, 1.0 - float(np.dot(mu_unit, v)))
        kappa = banerjee_kappa(r_bar, self.dim, self.kappa_cap)
        pwpe = kappa * drift

        # Causal Z-score strictly over past observations (0 .. t-1)
        if len(self.pwpe_history) >= 5:
            hist = np.asarray(self.pwpe_history, dtype=np.float64)
            std = float(np.std(hist))
            z_score = float((pwpe - float(np.mean(hist))) / max(1e-6, std))
        else:
            z_score = 0.0

        med_kappa = float(np.median(self.kappa_history)) if self.kappa_history else kappa
        kappa_ratio = kappa / max(1e-6, med_kappa)

        self.pwpe_history.append(pwpe)
        self.kappa_history.append(kappa)

        # Update running EMA resultant vector (preserving unnormalized length R = ||mu||)
        self.mu = (1.0 - self.alpha) * self.mu + self.alpha * v

        return {
            "drift": drift,
            "kappa": kappa,
            "kappa_ratio": kappa_ratio,
            "pwpe": pwpe,
            "z_score": z_score,
        }
