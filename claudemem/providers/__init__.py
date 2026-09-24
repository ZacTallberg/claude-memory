"""Pluggable providers: embeddings, reranker, contextual-retrieval enrichment.
Get instances via the factory functions in each module (they read Config and
degrade gracefully when an optional backend is unavailable)."""

import os as _os
from pathlib import Path as _Path


def model_cache_dir() -> str:
    """Where the local ONNX models live: <repo>/models, never %TEMP%.

    FastEmbed defaults its cache to ``tempfile.gettempdir()/fastembed_cache``. On these laptops
    that is %TEMP%, which disk cleanup and profile resets empty: the retired agent-memory layer
    silently fell back to keyword-only when its %TEMP% model was evicted, and on one workstation the
    claude-memory cache under %TEMP% was found recreated on 2026-09-21 (its CACHEDIR.TAG date).
    A pinned directory beside the code survives cleanup and is where a distributed install puts
    verified model files. ``FASTEMBED_CACHE_PATH`` still overrides it, and it is exported so
    every FastEmbed caller in this process (bake-off, selftest) resolves the same directory.
    """
    path = _os.environ.get("FASTEMBED_CACHE_PATH") or str(
        _Path(__file__).resolve().parents[2] / "models")
    _os.environ["FASTEMBED_CACHE_PATH"] = path
    return path
