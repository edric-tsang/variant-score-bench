"""Assembly of a keyed benchmark table from the published files.

The published prediction files hold a single ``score`` column and no variant
keys; each row corresponds to the row at the same position in the benchmark's
``test.parquet``. This module attaches the keys, producing one table in which
every score is identified by the variant it describes.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

#: Columns identifying a variant.
KEY_COLUMNS = ["chrom", "pos", "ref", "alt"]

#: Column name used inside every published prediction file.
SCORE_COLUMN = "score"

#: Glob matching prediction files in a benchmark laid out on disk.
PREDICTIONS_GLOB = "predictions/*.parquet"


class RowCountMismatchError(RuntimeError):
    """Raised when a prediction file does not align with the variant table.

    The published files carry no keys, so alignment rests on both files having
    the same number of rows in the same order. A mismatch means the attachment
    would silently associate scores with the wrong variants.
    """


def read_variants(test_path: str | Path) -> pd.DataFrame:
    """Read a benchmark's variant table.

    Raises
    ------
    ValueError
        If the expected key columns are absent.
    """
    variants = pd.read_parquet(test_path)
    missing = [c for c in KEY_COLUMNS if c not in variants.columns]
    if missing:
        raise ValueError(
            f"{test_path} is missing key column(s) {missing}; "
            f"found {list(variants.columns)}"
        )
    return variants


def read_scores(score_path: str | Path, model: str, n_variants: int) -> pd.Series:
    """Read one published prediction file as a named column.

    Parameters
    ----------
    n_variants:
        Row count of the variant table these scores must align with.

    Raises
    ------
    RowCountMismatchError
        If the file's row count differs from ``n_variants``.
    """
    frame = pd.read_parquet(score_path)

    if len(frame) != n_variants:
        raise RowCountMismatchError(
            f"{model}: {len(frame)} scores for {n_variants} variants in "
            f"{score_path}; the file does not align with the variant table"
        )

    if SCORE_COLUMN in frame.columns:
        column = frame[SCORE_COLUMN]
    elif frame.shape[1] == 1:
        column = frame.iloc[:, 0]
    else:
        raise ValueError(
            f"{score_path} has no {SCORE_COLUMN!r} column and is not "
            f"single-column; found {list(frame.columns)}"
        )

    return column.to_numpy()


def attach_scores(
    test_path: str | Path,
    score_paths: dict[str, str | Path],
) -> pd.DataFrame:
    """Build the keyed benchmark table.

    Scores are attached by row position, which is the only correspondence the
    published files provide, and must therefore happen before any filtering or
    reordering of the variant table. The result is keyed, so everything
    downstream can join on :data:`KEY_COLUMNS`.

    Returns
    -------
    The variant table with one additional column per model.
    """
    variants = read_variants(test_path)
    n_variants = len(variants)

    table = variants.copy()
    for model, path in score_paths.items():
        table[model] = read_scores(path, model=model, n_variants=n_variants)
    return table


def join_candidate(
    table: pd.DataFrame,
    candidate: pd.DataFrame,
    *,
    name: str = "candidate",
    score_column: str = SCORE_COLUMN,
) -> pd.DataFrame:
    """Join a candidate model's scores onto the keyed benchmark table.

    Unlike the published files, candidate scores are joined on the variant
    keys, so they need not be ordered to match the benchmark.

    Parameters
    ----------
    candidate:
        Frame with :data:`KEY_COLUMNS` plus ``score_column``.
    name:
        Column name to give the candidate's scores in the result.

    Raises
    ------
    ValueError
        If required columns are absent, or if the candidate contains duplicate
        variant keys, which would multiply rows on the join.
    """
    required = KEY_COLUMNS + [score_column]
    missing = [c for c in required if c not in candidate.columns]
    if missing:
        raise ValueError(
            f"candidate scores are missing column(s) {missing}; "
            f"found {list(candidate.columns)}"
        )

    duplicated = candidate.duplicated(subset=KEY_COLUMNS).sum()
    if duplicated:
        raise ValueError(
            f"candidate scores contain {duplicated} duplicate variant key(s); "
            "each variant must appear once"
        )

    incoming = candidate[required].rename(columns={score_column: name})
    incoming = incoming.astype({"chrom": table["chrom"].dtype})

    merged = table.merge(incoming, on=KEY_COLUMNS, how="left", validate="one_to_one")
    return merged


def coverage(table: pd.DataFrame, model: str) -> float:
    """Fraction of benchmark variants that ``model`` scored."""
    return float(table[model].notna().mean())
