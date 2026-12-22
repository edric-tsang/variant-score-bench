"""Comparison metrics for variant scores.

Scores from different models are on unrelated scales and, in the published
files, not all in the same direction. Every metric here is rank-based and
operates on *oriented* scores, in which larger values always mean more
deleterious.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .registry import higher_is_deleterious

#: Resamples used for bootstrap standard errors, matching the published analysis.
DEFAULT_N_BOOTSTRAP = 1000


def orient(scores: pd.Series | np.ndarray, model: str) -> np.ndarray:
    """Return ``scores`` oriented so that larger means more deleterious.

    The published prediction files store lower = more deleterious, with two
    exceptions recorded in the registry. Candidate models default to the same
    convention; pass an explicit orientation via
    :func:`variant_score_bench.registry.higher_is_deleterious` overrides if yours differs.
    """
    values = np.asarray(scores, dtype=float)
    return values if higher_is_deleterious(model) else -values


def binarize(labels: pd.Series, positive: str | bool | None = None) -> np.ndarray:
    """Convert a benchmark's label column to a boolean positive-class mask.

    Parameters
    ----------
    positive:
        Value denoting the positive class. If ``None``, it is inferred:
        boolean labels use ``True``; two-valued string labels use whichever
        value is a recognised positive term.

    Raises
    ------
    ValueError
        If the positive class cannot be inferred, or ``positive`` is absent
        from the column.
    """
    if positive is not None:
        if positive not in set(labels.unique()):
            raise ValueError(
                f"positive label {positive!r} not present; "
                f"found {sorted(map(str, labels.unique()))}"
            )
        return (labels == positive).to_numpy()

    values = set(labels.dropna().unique())

    if values <= {True, False}:
        return labels.fillna(False).astype(bool).to_numpy()

    known_positive = {"pathogenic", "positive", "causal", "true", "deleterious"}
    candidates = {v for v in values if str(v).strip().lower() in known_positive}

    if len(candidates) != 1 or len(values) != 2:
        raise ValueError(
            "cannot infer the positive class from labels "
            f"{sorted(map(str, values))}; pass positive=..."
        )
    return (labels == candidates.pop()).to_numpy()


@dataclass(frozen=True)
class ModelResult:
    """Metrics for one model on one benchmark."""

    model: str
    n: int
    n_positive: int
    n_negative: int
    coverage: float
    auprc: float
    auroc: float
    auprc_se: float | None = None
    auroc_se: float | None = None

    @property
    def baseline_auprc(self) -> float:
        """AUPRC of an uninformative score: the positive-class proportion."""
        return self.n_positive / self.n if self.n else float("nan")


@dataclass(frozen=True)
class Comparison:
    """Metrics for every compared model, plus paired differences."""

    results: list[ModelResult]
    #: Variants scored by every compared model, when the intersection policy
    #: was used; otherwise the benchmark size.
    n: int
    n_positive: int
    n_negative: int
    reference: str | None = None
    #: model -> (delta AUPRC vs reference, standard error of the delta)
    deltas: dict[str, tuple[float, float]] = field(default_factory=dict)

    def to_frame(self) -> pd.DataFrame:
        """Results as a table, ordered by AUPRC."""
        frame = pd.DataFrame([vars(r) for r in self.results])
        if self.deltas:
            frame["delta_auprc"] = frame["model"].map(
                lambda m: self.deltas.get(m, (np.nan, np.nan))[0]
            )
            frame["delta_auprc_se"] = frame["model"].map(
                lambda m: self.deltas.get(m, (np.nan, np.nan))[1]
            )
        return frame.sort_values("auprc", ascending=False, ignore_index=True)


def _stratified_indices(
    positive: np.ndarray,
    n_bootstrap: int,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """Resample positives and negatives separately, preserving both counts."""
    pos_idx = np.flatnonzero(positive)
    neg_idx = np.flatnonzero(~positive)
    return [
        np.concatenate(
            (
                rng.choice(pos_idx, size=pos_idx.size, replace=True),
                rng.choice(neg_idx, size=neg_idx.size, replace=True),
            )
        )
        for _ in range(n_bootstrap)
    ]


def compare(
    table: pd.DataFrame,
    models: list[str],
    *,
    label_column: str = "label",
    positive: str | bool | None = None,
    policy: str = "intersection",
    reference: str | None = None,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    seed: int = 0,
) -> Comparison:
    """Score every model in ``models`` on ``table`` and compare them.

    Parameters
    ----------
    policy:
        ``"intersection"`` evaluates every model on the variants all of them
        scored, which is how the published analysis reports its figures and
        the only setting under which the numbers are directly comparable.
        ``"pairwise"`` evaluates each model on whatever it scored, so n
        differs between models.
    reference:
        Model to compute paired differences against, typically the baseline
        being challenged. Differences use shared bootstrap resamples, so the
        standard error is on the difference itself.
    n_bootstrap:
        Resamples for standard errors; 0 disables them.

    Raises
    ------
    ValueError
        For an unknown policy, a missing column, or an empty evaluation set.
    """
    if policy not in {"intersection", "pairwise"}:
        raise ValueError(f"unknown policy {policy!r}")

    missing = [m for m in models if m not in table.columns]
    if missing:
        raise ValueError(f"table has no column(s) {missing}")
    if label_column not in table.columns:
        raise ValueError(f"table has no {label_column!r} column")

    n_benchmark = len(table)
    coverages = {m: float(table[m].notna().mean()) for m in models}

    if policy == "intersection":
        keep = table[models].notna().all(axis=1)
        evaluated = table.loc[keep]
        if evaluated.empty:
            raise ValueError(
                "no variant was scored by every model; "
                "use policy='pairwise' or compare fewer models"
            )
        subsets = {m: evaluated for m in models}
    else:
        subsets = {m: table.loc[table[m].notna()] for m in models}
        evaluated = table

    rng = np.random.default_rng(seed)
    results: list[ModelResult] = []
    oriented_cache: dict[str, np.ndarray] = {}

    shared_positive = binarize(evaluated[label_column], positive)
    shared_resamples = (
        _stratified_indices(shared_positive, n_bootstrap, rng)
        if n_bootstrap and policy == "intersection"
        else []
    )

    for model in models:
        subset = subsets[model]
        y = binarize(subset[label_column], positive)
        if y.all() or not y.any():
            raise ValueError(
                f"{model}: evaluation set contains only one class; "
                "metrics are undefined"
            )

        scores = orient(subset[model], model)
        oriented_cache[model] = scores

        auprc = float(average_precision_score(y, scores))
        auroc = float(roc_auc_score(y, scores))

        if n_bootstrap:
            resamples = (
                shared_resamples
                if shared_resamples
                else _stratified_indices(y, n_bootstrap, rng)
            )
            boot_auprc = np.array(
                [average_precision_score(y[i], scores[i]) for i in resamples]
            )
            boot_auroc = np.array([roc_auc_score(y[i], scores[i]) for i in resamples])
            auprc_se = float(boot_auprc.std(ddof=1))
            auroc_se = float(boot_auroc.std(ddof=1))
        else:
            auprc_se = auroc_se = None

        results.append(
            ModelResult(
                model=model,
                n=len(subset),
                n_positive=int(y.sum()),
                n_negative=int((~y).sum()),
                coverage=coverages[model],
                auprc=auprc,
                auroc=auroc,
                auprc_se=auprc_se,
                auroc_se=auroc_se,
            )
        )

    deltas: dict[str, tuple[float, float]] = {}
    if reference is not None:
        if reference not in models:
            raise ValueError(f"reference {reference!r} is not among the models")
        if policy != "intersection":
            raise ValueError("paired differences require policy='intersection'")

        ref_scores = oriented_cache[reference]
        ref_auprc = average_precision_score(shared_positive, ref_scores)

        for model in models:
            scores = oriented_cache[model]
            point = float(average_precision_score(shared_positive, scores) - ref_auprc)
            if shared_resamples:
                diffs = np.array(
                    [
                        average_precision_score(shared_positive[i], scores[i])
                        - average_precision_score(shared_positive[i], ref_scores[i])
                        for i in shared_resamples
                    ]
                )
                se = float(diffs.std(ddof=1))
            else:
                se = float("nan")
            deltas[model] = (point, se)

    return Comparison(
        results=results,
        n=len(evaluated) if policy == "intersection" else n_benchmark,
        n_positive=int(shared_positive.sum()),
        n_negative=int((~shared_positive).sum()),
        reference=reference,
        deltas=deltas,
    )


def rank_agreement(
    table: pd.DataFrame, a: str, b: str, *, top_fraction: float = 0.01
) -> dict[str, float]:
    """Agreement between two models' rankings.

    Returns Spearman correlation over variants both models scored, and the
    overlap of their most-deleterious ``top_fraction``. Low correlation with
    comparable performance indicates the models carry different information.
    """
    both = table[[a, b]].dropna()
    if both.empty:
        return {"spearman": float("nan"), "top_overlap": float("nan"), "n": 0}

    sa = pd.Series(orient(both[a], a))
    sb = pd.Series(orient(both[b], b))

    k = max(1, round(len(both) * top_fraction))
    top_a = set(sa.nlargest(k).index)
    top_b = set(sb.nlargest(k).index)

    return {
        "spearman": float(sa.corr(sb, method="spearman")),
        "top_overlap": len(top_a & top_b) / k,
        "n": len(both),
    }
