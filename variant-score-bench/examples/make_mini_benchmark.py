#!/usr/bin/env python3
"""Build a small benchmark laid out exactly as the published ones.

Produces, under ``examples/mini_benchmark``:

    test.parquet                  chrom, pos, ref, alt, label
    predictions/Baseline-Strong.parquet   a single `score` column
    predictions/Baseline-Weak.parquet
    predictions/Baseline-Partial.parquet  with missing values

The variants are synthetic. The point is that the harness can be run end to
end — including the dummy candidate — with no network access, so the shape of
the pipeline is testable independently of the real benchmarks.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = HERE / "mini_benchmark"

N_POSITIVE = 200
N_NEGATIVE = 800
SEED = 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        default=None,
        help="where to write the benchmark (default: beside this script)",
    )
    args = parser.parse_args()
    root = Path(args.out_dir) / "mini_benchmark" if args.out_dir else DEFAULT_ROOT

    rng = np.random.default_rng(SEED)
    n = N_POSITIVE + N_NEGATIVE

    positive = np.zeros(n, dtype=bool)
    positive[:N_POSITIVE] = True
    rng.shuffle(positive)

    variants = pd.DataFrame(
        {
            "chrom": rng.choice([str(c) for c in range(1, 23)], size=n),
            "pos": rng.integers(10_000, 250_000_000, size=n),
            "ref": rng.choice(list("ACGT"), size=n),
            "label": np.where(positive, "Pathogenic", "Benign"),
        }
    )
    # Ensure alt differs from ref, and that keys are unique.
    shift = rng.integers(1, 4, size=n)
    nucleotides = np.array(list("ACGT"))
    ref_index = np.searchsorted(nucleotides, variants["ref"].to_numpy())
    variants["alt"] = nucleotides[(ref_index + shift) % 4]
    variants = variants.drop_duplicates(subset=["chrom", "pos", "ref", "alt"])
    variants = variants[["chrom", "pos", "ref", "alt", "label"]].reset_index(drop=True)

    positive = variants["label"].eq("Pathogenic").to_numpy()
    n = len(variants)

    root.mkdir(parents=True, exist_ok=True)
    (root / "predictions").mkdir(exist_ok=True)
    variants.to_parquet(root / "test.parquet", index=False)

    # Published convention: lower = more deleterious.
    strong = rng.standard_normal(n) - 2.0 * positive
    weak = rng.standard_normal(n) - 0.4 * positive

    partial = rng.standard_normal(n) - 1.0 * positive
    dropped = rng.choice(n, size=n // 5, replace=False)
    partial[dropped] = np.nan

    for name, values in {
        "Baseline-Strong": strong,
        "Baseline-Weak": weak,
        "Baseline-Partial": partial,
    }.items():
        pd.DataFrame({"score": values}).to_parquet(
            root / "predictions" / f"{name}.parquet", index=False
        )

    print(f"wrote {n} variants ({positive.sum()} positive) to {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
