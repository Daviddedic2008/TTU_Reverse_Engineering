"""Loaders for the spec layer's reverse-engineered data tables.

These were previously hardcoded inside json_maker.py's main(); they are
shipped as data so experiments and encoders can reuse them.
"""

import json
from pathlib import Path
from functools import lru_cache

_DATA_DIR = Path(__file__).resolve().parent / "data"

@lru_cache(maxsize=None)
def _load(name: str) -> dict:
    with open(_DATA_DIR / name, encoding="utf-8") as f:
        return json.load(f)

@lru_cache(maxsize=None)
def scheduling_enums() -> dict:
    """USCHED_INFO and BATCH_T enumerations (reverse-engineered)."""
    return _load("scheduling.json")

@lru_cache(maxsize=None)
def usched_info() -> dict:
    return scheduling_enums()["USCHED_INFO"]

@lru_cache(maxsize=None)
def batch_t() -> dict:
    return scheduling_enums()["BATCH_T"]
