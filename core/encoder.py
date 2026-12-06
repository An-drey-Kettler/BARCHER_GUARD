#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
core/encoder.py — Single-instance offline 384D unit-hypersphere encoder.
Shared across Stream Guard (BLUE_FLAX) and Reasoning Guard (COMPASS v7)
to stay strictly under 940 MB peak RAM on Intel Core i3.
PROJECT_BARCHER_GUARD | BARCHER (Beacon-3, Architect, & Operator)
"""
import numpy as np
from sentence_transformers import SentenceTransformer

DEFAULT_MODEL = "all-MiniLM-L6-v2"
_ENCODER_INSTANCE = None


def get_encoder(model_name: str = DEFAULT_MODEL) -> SentenceTransformer:
    """Lazy singleton loader: loads weights once offline on CPU."""
    global _ENCODER_INSTANCE
    if _ENCODER_INSTANCE is None:
        _ENCODER_INSTANCE = SentenceTransformer(
            model_name, device="cpu", local_files_only=True
        )
    return _ENCODER_INSTANCE


def encode_unit(texts, model_name: str = DEFAULT_MODEL) -> np.ndarray:
    """Encode a string or list of strings into L2-normalized 384D vectors."""
    model = get_encoder(model_name)
    vecs = model.encode(
        texts, normalize_embeddings=True, show_progress_bar=False
    )
    return np.asarray(vecs, dtype=np.float32)
