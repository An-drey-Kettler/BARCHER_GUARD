#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
unified_guard.py — Dual-Circuit Edge Guardrail (Stream + Reasoning) with
PASS / WARN / BLOCK protocol and JSONL + TXT telemetry.
PROJECT_BARCHER_GUARD | BARCHER (Beacon-3, Architect, & Operator)
"""
import json
import time
import numpy as np
from pathlib import Path
from core.encoder import encode_unit
from core.vmf import IncrementalVMFTracker
from core.polarity import ReasoningTrajectoryAuditor

class BarcherGuard:
    """Unified edge guardrail sharing a single offline 384D encoder."""

    def __init__(self, log_dir: str = "PHASE_EVENTS", session_name: str = "guard_session"):
        self.stream = IncrementalVMFTracker(dim=384, alpha=0.15, window=500)
        self.reasoning = ReasoningTrajectoryAuditor(dim=384)
        self.task_active = False
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.log_dir / f"{session_name}.jsonl"
        self.txt_path = self.log_dir / f"{session_name}.txt"
        self.events = []

    def begin_reasoning_task(self, prompt_text: str):
        self.reasoning.start_task(prompt_text)
        self.task_active = True

    def evaluate_chunk(self, text: str, mode: str = "auto") -> dict:
        t0 = time.perf_counter()
        if not text or not text.strip():
            record = {
                "step": len(self.events) + 1,
                "verdict": "INVALID_EMBEDDING",
                "reasons": ["EMPTY_TEXT"],
                "embed_ms": 0.0,
                "math_ms": 0.0,
                "stream": None,
                "reasoning": None,
                "text_preview": "",
            }
            self.events.append(record)
            with self.jsonl_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            return record
        vec = encode_unit(text)
        v_norm = float(np.linalg.norm(vec))
        if v_norm < 1e-8:
            record = {
                "step": len(self.events) + 1,
                "verdict": "INVALID_EMBEDDING",
                "reasons": ["ZERO_VECTOR"],
                "embed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "math_ms": 0.0,
                "stream": None,
                "reasoning": None,
                "text_preview": text[:90],
            }
            self.events.append(record)
            with self.jsonl_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            return record
        embed_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        s_metrics = self.stream.step(vec)
        use_reasoning = (mode == "reasoning") or (mode == "auto" and self.task_active)
        r_metrics = self.reasoning.audit_step(text, vec) if use_reasoning else None
        math_ms = (time.perf_counter() - t1) * 1000.0

        verdict, reasons = self._decide(s_metrics, r_metrics)
        record = {
            "step": len(self.events) + 1,
            "verdict": verdict,
            "reasons": reasons,
            "embed_ms": round(embed_ms, 2),
            "math_ms": round(math_ms, 3),
            "stream": {k: round(v, 4) for k, v in s_metrics.items()},
            "reasoning": (
                {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r_metrics.items()}
                if r_metrics
                else None
            ),
            "text_preview": text[:90],
        }
        self.events.append(record)
        with self.jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record

    def _decide(self, s: dict, r: dict):
        reasons = []
        z = s["z_score"]
        k_ratio = s["kappa_ratio"]

        if z >= 4.0:
            reasons.append(f"STREAM_CRITICAL_SHIFT(Z={z:.2f})")
        if r and r["conflict"]:
            reasons.append("REASONING_POLARITY_OR_STAGNATION_CONFLICT")
        if reasons:
            return "BLOCK", reasons

        if 2.0 <= z < 4.0:
            reasons.append(f"STREAM_PHASE_DRIFT(Z={z:.2f})")
        if k_ratio < 0.80:
            reasons.append(f"PRECISION_DROP(kappa_ratio={k_ratio:.2f})")
        if r and r["reasoning_pwpe"] > 520.0:
            reasons.append(f"HIGH_REASONING_PWPE({r['reasoning_pwpe']:.1f})")
        if reasons:
            return "WARN", reasons

        return "PASS", ["NOMINAL_TRAJECTORY"]

    def export_summary(self) -> Path:
        counts = {"PASS": 0, "WARN": 0, "BLOCK": 0, "INVALID_EMBEDDING": 0}
        for ev in self.events:
            counts[ev["verdict"]] = counts.get(ev["verdict"], 0) + 1
        lines = [
            "=" * 76,
            "PROJECT_BARCHER_GUARD — Unified Dual-Circuit Telemetry Summary",
            "=" * 76,
            f"Total Steps Evaluated : {len(self.events)}",
            f"Verdict Distribution  : PASS={counts['PASS']} | WARN={counts['WARN']} | BLOCK={counts['BLOCK']} | INVALID_EMBEDDING={counts['INVALID_EMBEDDING']}",
            f"JSONL Telemetry Log   : {self.jsonl_path}",
            "-" * 76,
        ]
        for ev in self.events:
            r_pwpe = ev["reasoning"]["reasoning_pwpe"] if ev.get("reasoning") else 0.0
            if ev.get("stream") is None:
                z_str = "n/a"
            else:
                z_str = f"{ev['stream']['z_score']:+5.2f}"
            lines.append(
                f"[{ev['step']:02d}] {ev['verdict']:<18} | Z={z_str} | "
                f"R_PWPE={r_pwpe:6.1f} | math={ev['math_ms']:.2f}ms | {', '.join(ev['reasons'])}"
            )
        lines.append("=" * 76)
        self.txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return self.txt_path

