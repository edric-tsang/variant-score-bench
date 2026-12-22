"""Tests for orientation, label handling and comparison metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from variant_score_bench import metrics


@pytest.fixture
def table() -> pd.DataFrame:
    """A benchmark where one model is informative and one is constant."""
    rng = np.random.default_rng(0)
    n_pos, n_neg = 100, 400
    positive = np.r_[np.ones(n_pos, bool), np.zeros(n_neg, bool)]

    return pd.DataFrame(
        {
            "chrom": ["1"] * (n_pos + n_neg),
            "pos": np.arange(n_pos + n_neg),
            "ref": ["A"] * (n_pos + n_neg),
            "alt": ["G"] * (n_pos + n_neg),
            "label": np.where(positive, "Pathogenic", "Benign"),
            # published convention: lower = more deleterious
            "Good": rng.standard_normal(n_pos + n_neg) - 3.0 * positive,
            "Constant": np.zeros(n_pos + n_neg),
        }
    )


# --------------------------------------------------------------------------
# orientation
# --------------------------------------------------------------------------


def test_orientation_flips_published_convention():
    scores = pd.Series([-3.0, 1.0])
    assert metrics.orient(scores, "GPN-Star-V100").tolist() == [3.0, -1.0]


def test_orientation_leaves_higher_is_deleterious_models_alone():
    scores = pd.Series([-3.0, 1.0])
    assert metrics.orient(scores, "AlphaMissense").tolist() == [-3.0, 1.0]


def test_wrong_orientation_would_invert_the_result(table):
    """Guards the failure mode: a sign error produces a sub-chance AUROC."""
    good = metrics.compare(table, ["Good"], n_bootstrap=0).results[0]
    assert good.auroc > 0.9

    flipped = table.rename(columns={"Good": "AlphaMissense"})
    wrong = metrics.compare(flipped, ["AlphaMissense"], n_bootstrap=0).results[0]
    assert wrong.auroc < 0.1


# --------------------------------------------------------------------------
# labels
# --------------------------------------------------------------------------


def test_positive_class_inferred_from_strings():
    labels = pd.Series(["Pathogenic", "Benign", "Pathogenic"])
    assert metrics.binarize(labels).tolist() == [True, False, True]


def test_positive_class_inferred_from_booleans():
    labels = pd.Series([True, False, True])
    assert metrics.binarize(labels).tolist() == [True, False, True]


def test_ambiguous_labels_require_an_explicit_positive():
    labels = pd.Series(["A", "B", "A"])
    with pytest.raises(ValueError, match="cannot infer"):
        metrics.binarize(labels)
    assert metrics.binarize(labels, positive="A").tolist() == [True, False, True]


def test_absent_positive_label_is_an_error():
    labels = pd.Series(["Pathogenic", "Benign"])
    with pytest.raises(ValueError, match="not present"):
        metrics.binarize(labels, positive="Causal")


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------


def test_constant_scores_are_uninformative(table):
    """A constant score must land on the floor: AUROC 0.5, AUPRC = prevalence."""
    result = metrics.compare(table, ["Constant"], n_bootstrap=0).results[0]
    assert result.auroc == pytest.approx(0.5)
    assert result.auprc == pytest.approx(result.baseline_auprc, abs=1e-6)
    assert result.baseline_auprc == pytest.approx(100 / 500)


def test_informative_model_beats_constant(table):
    comparison = metrics.compare(table, ["Good", "Constant"], n_bootstrap=0)
    frame = comparison.to_frame()
    assert frame.loc[0, "model"] == "Good"
    assert frame.loc[0, "auprc"] > frame.loc[1, "auprc"]


def test_bootstrap_reports_standard_errors(table):
    result = metrics.compare(table, ["Good"], n_bootstrap=50, seed=1).results[0]
    assert result.auprc_se is not None and 0 < result.auprc_se < 0.5


def test_paired_delta_against_reference(table):
    comparison = metrics.compare(
        table, ["Good", "Constant"], reference="Good", n_bootstrap=50
    )
    assert comparison.deltas["Good"][0] == pytest.approx(0.0)
    delta, se = comparison.deltas["Constant"]
    assert delta < 0
    assert se > 0


def test_intersection_policy_evaluates_a_common_variant_set(table):
    """Missing values shrink the evaluated set for every model alike."""
    partial = table.copy()
    partial.loc[:49, "Constant"] = np.nan

    comparison = metrics.compare(partial, ["Good", "Constant"], n_bootstrap=0)
    assert comparison.n == len(table) - 50
    assert {r.n for r in comparison.results} == {len(table) - 50}
    coverages = {r.model: r.coverage for r in comparison.results}
    assert coverages["Good"] == pytest.approx(1.0)
    assert coverages["Constant"] == pytest.approx(0.9)


def test_pairwise_policy_evaluates_each_model_on_what_it_scored(table):
    partial = table.copy()
    partial.loc[:49, "Constant"] = np.nan

    comparison = metrics.compare(
        partial, ["Good", "Constant"], policy="pairwise", n_bootstrap=0
    )
    by_model = {r.model: r.n for r in comparison.results}
    assert by_model["Good"] == len(table)
    assert by_model["Constant"] == len(table) - 50


def test_paired_deltas_require_the_intersection_policy(table):
    with pytest.raises(ValueError, match="require policy"):
        metrics.compare(
            table, ["Good", "Constant"], reference="Good", policy="pairwise"
        )


def test_missing_column_is_an_error(table):
    with pytest.raises(ValueError, match="no column"):
        metrics.compare(table, ["NotPresent"])


# --------------------------------------------------------------------------
# agreement
# --------------------------------------------------------------------------


def test_identical_models_agree_completely(table):
    table = table.copy()
    table["Copy"] = table["Good"]
    agreement = metrics.rank_agreement(table, "Good", "Copy")
    assert agreement["spearman"] == pytest.approx(1.0)
    assert agreement["top_overlap"] == pytest.approx(1.0)


def test_agreement_uses_only_variants_both_models_scored(table):
    table = table.copy()
    table["Sparse"] = table["Good"]
    table.loc[:99, "Sparse"] = np.nan
    assert metrics.rank_agreement(table, "Good", "Sparse")["n"] == len(table) - 100
