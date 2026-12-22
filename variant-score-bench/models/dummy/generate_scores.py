#!/usr/bin/env python3
"""Generate variant scores for a dummy model.

This exists so the candidate side of the harness can be exercised without a
real model. It produces a score file in the format every candidate must
supply:

    chrom, pos, ref, alt, score

Modes
-----
constant   every variant scores 0. Uninformative by construction: AUROC 0.5
           and AUPRC equal to the positive-class proportion. Useful as a floor
           that any real model must clear.
random     scores drawn from a standard normal, seeded. Also uninformative in
           expectation, but with the tie structure a real model would have.
partial    a deliberately weak signal: random scores nudged by the label, to
           check that the harness detects a model that is better than chance
           without being good.

``partial`` reads the labels and is therefore only a diagnostic for the
harness, never a model.

Examples
--------
    python generate_scores.py --variants test.parquet --out dummy.parquet
    python generate_scores.py --dataset clinvar --mode random --out dummy.parquet
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

KEY_COLUMNS = ["chrom", "pos", "ref", "alt"]


def load_variants(
    variants: str | None, dataset: str | None, revision: str
) -> pd.DataFrame:
    if (variants is None) == (dataset is None):
        raise SystemExit("pass exactly one of --variants or --dataset")

    if variants is not None:
        return pd.read_parquet(variants)

    from variant_score_bench import discover, fetch

    contents = discover(dataset, revision=revision)
    test_path, _ = fetch(contents, models=[])
    return pd.read_parquet(test_path)


def score(
    frame: pd.DataFrame, mode: str, seed: int, strength: float
) -> np.ndarray:
    rng = np.random.default_rng(seed)

    if mode == "constant":
        return np.zeros(len(frame))

    if mode == "random":
        return rng.standard_normal(len(frame))

    if mode == "partial":
        if "label" not in frame.columns:
            raise SystemExit("--mode partial needs a label column")
        labels = frame["label"]
        positive = (
            labels.astype(bool)
            if labels.dtype == bool
            else labels.astype(str).str.lower().eq("pathogenic")
        )
        # Published convention: lower = more deleterious.
        return rng.standard_normal(len(frame)) - strength * positive.to_numpy()

    raise SystemExit(f"unknown mode {mode!r}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_argument_group("variant source")
    source.add_argument("--variants", help="path to a benchmark test.parquet")
    source.add_argument("--dataset", help="benchmark name, fetched from the Hub")
    source.add_argument("--revision", default="main")

    parser.add_argument(
        "--mode", choices=["constant", "random", "partial"], default="constant"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--strength",
        type=float,
        default=0.5,
        help="signal size for --mode partial",
    )
    parser.add_argument("--out", required=True, help="output parquet path")
    args = parser.parse_args()

    frame = load_variants(args.variants, args.dataset, args.revision)
    missing = [c for c in KEY_COLUMNS if c not in frame.columns]
    if missing:
        raise SystemExit(f"variant table is missing {missing}")

    out = frame[KEY_COLUMNS].copy()
    out["score"] = score(frame, args.mode, args.seed, args.strength)

    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    print(f"wrote {len(out)} scores ({args.mode}) to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
