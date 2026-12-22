"""variant-score-bench: a benchmark harness for comparing variant scores.

Retrieves the variant tables and published model scores released with
GPN-Star, attaches them into one keyed table, and compares a candidate
model's scores against them on the same variants.
"""

from __future__ import annotations

from .hub import BenchmarkContents, BenchmarkLayoutError, discover, fetch
from .load import (
    KEY_COLUMNS,
    RowCountMismatchError,
    attach_scores,
    coverage,
    join_candidate,
    read_variants,
)
from .registry import (
    Benchmark,
    UnknownBenchmarkError,
    higher_is_deleterious,
    list_benchmarks,
    resolve,
)

__all__ = [
    "KEY_COLUMNS",
    "Benchmark",
    "BenchmarkContents",
    "BenchmarkLayoutError",
    "RowCountMismatchError",
    "UnknownBenchmarkError",
    "attach_scores",
    "coverage",
    "discover",
    "fetch",
    "higher_is_deleterious",
    "join_candidate",
    "list_benchmarks",
    "read_variants",
    "resolve",
]

__version__ = "0.1.0"
