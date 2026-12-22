"""End-to-end comparison: benchmark in, metrics out."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .hub import discover, fetch
from .load import PREDICTIONS_GLOB, attach_scores, join_candidate
from .metrics import Comparison, compare


def _local_benchmark(directory: str | Path) -> tuple[Path, dict[str, Path]]:
    """Resolve a benchmark laid out on disk as it is published.

    Expects ``test.parquet`` and a ``predictions/`` directory beside it.
    """
    root = Path(directory)
    test_path = root / "test.parquet"
    if not test_path.exists():
        raise FileNotFoundError(f"{test_path} does not exist")

    score_paths = {p.stem: p for p in sorted(root.glob(PREDICTIONS_GLOB))}
    return test_path, score_paths


def build_table(
    dataset: str | None = None,
    *,
    local_dir: str | Path | None = None,
    models: list[str] | None = None,
    candidate: str | Path | pd.DataFrame | None = None,
    candidate_name: str = "candidate",
    revision: str = "main",
    cache_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Assemble the keyed table of variants, published scores and a candidate.

    Exactly one of ``dataset`` (fetched from Hugging Face) or ``local_dir``
    (already on disk) must be given.
    """
    if (dataset is None) == (local_dir is None):
        raise ValueError("pass exactly one of dataset or local_dir")

    if local_dir is not None:
        test_path, score_paths = _local_benchmark(local_dir)
        if models is not None:
            unknown = [m for m in models if m not in score_paths]
            if unknown:
                raise KeyError(f"no local scores for {unknown}")
            score_paths = {m: score_paths[m] for m in models}
    else:
        contents = discover(dataset, revision=revision)
        test_path, score_paths = fetch(
            contents, models=models, cache_dir=cache_dir
        )

    table = attach_scores(test_path, score_paths)

    if candidate is not None:
        frame = (
            candidate
            if isinstance(candidate, pd.DataFrame)
            else pd.read_parquet(candidate)
        )
        table = join_candidate(table, frame, name=candidate_name)

    return table


def run(
    dataset: str | None = None,
    *,
    local_dir: str | Path | None = None,
    models: list[str] | None = None,
    candidate: str | Path | pd.DataFrame | None = None,
    candidate_name: str = "candidate",
    reference: str | None = None,
    label_column: str = "label",
    positive: str | bool | None = None,
    policy: str = "intersection",
    n_bootstrap: int = 1000,
    seed: int = 0,
    revision: str = "main",
    cache_dir: str | Path | None = None,
) -> tuple[pd.DataFrame, Comparison]:
    """Fetch a benchmark, attach scores, and compare every model on it.

    Returns the keyed table and the comparison, so that the inputs to any
    reported number remain inspectable.
    """
    table = build_table(
        dataset,
        local_dir=local_dir,
        models=models,
        candidate=candidate,
        candidate_name=candidate_name,
        revision=revision,
        cache_dir=cache_dir,
    )

    compared = [c for c in table.columns if c in (models or []) ] or [
        c for c in table.columns if c not in _NON_SCORE_COLUMNS
    ]
    if candidate is not None and candidate_name not in compared:
        compared.append(candidate_name)

    result = compare(
        table,
        compared,
        label_column=label_column,
        positive=positive,
        policy=policy,
        reference=reference,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    return table, result


#: Columns of the variant table that are never model scores.
_NON_SCORE_COLUMNS = frozenset(
    {"chrom", "pos", "ref", "alt", "label", "id", "review_status", "consequence"}
)
