"""Tests for benchmark resolution and score attachment.

These run offline: the published files are simulated on disk so that the
attachment rules can be tested without network access.
"""

from __future__ import annotations

import pandas as pd
import pytest

from variant_score_bench import load, registry

# --------------------------------------------------------------------------
# registry
# --------------------------------------------------------------------------


def test_alias_resolves_to_canonical_repo():
    assert registry.resolve("clinvar").repo_id == "songlab/clinvar_vs_benign"
    assert registry.resolve("ClinVar").repo_id == "songlab/clinvar_vs_benign"
    assert registry.resolve("ukb-nc").name == "ukb_finemapped_nc_traitgym"


def test_fully_qualified_repo_is_passed_through():
    benchmark = registry.resolve("someone/their_benchmark")
    assert benchmark.repo_id == "someone/their_benchmark"


def test_unknown_name_raises():
    with pytest.raises(registry.UnknownBenchmarkError):
        registry.resolve("not_a_benchmark")


def test_score_direction_defaults_to_lower_is_deleterious():
    assert registry.higher_is_deleterious("GPN-Star-V100") is False
    assert registry.higher_is_deleterious("CADD") is False
    assert registry.higher_is_deleterious("AlphaMissense") is True
    assert registry.higher_is_deleterious("GPN-Star-V100_AF_adjusted") is True


# --------------------------------------------------------------------------
# fixtures simulating the published layout
# --------------------------------------------------------------------------


@pytest.fixture
def variants() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "chrom": ["1", "1", "2"],
            "pos": [100, 200, 300],
            "ref": ["A", "C", "G"],
            "alt": ["G", "T", "A"],
            "label": ["Pathogenic", "Benign", "Pathogenic"],
        }
    )


@pytest.fixture
def published(tmp_path, variants):
    """Write a variant table and one prediction file, as published."""
    test_path = tmp_path / "test.parquet"
    variants.to_parquet(test_path, index=False)

    score_path = tmp_path / "GPN-Star-V100.parquet"
    pd.DataFrame({"score": [-3.0, -0.1, -2.5]}).to_parquet(score_path, index=False)
    return test_path, {"GPN-Star-V100": score_path}


# --------------------------------------------------------------------------
# attachment
# --------------------------------------------------------------------------


def test_scores_attach_by_row_position(published):
    test_path, score_paths = published
    table = load.attach_scores(test_path, score_paths)

    assert list(table.columns)[-1] == "GPN-Star-V100"
    assert table.loc[0, "GPN-Star-V100"] == pytest.approx(-3.0)
    assert table.loc[2, "GPN-Star-V100"] == pytest.approx(-2.5)
    assert len(table) == 3


def test_row_count_mismatch_is_an_error(tmp_path, variants):
    """A short prediction file must fail loudly, not misalign silently."""
    test_path = tmp_path / "test.parquet"
    variants.to_parquet(test_path, index=False)

    short = tmp_path / "Truncated.parquet"
    pd.DataFrame({"score": [-3.0, -0.1]}).to_parquet(short, index=False)

    with pytest.raises(load.RowCountMismatchError):
        load.attach_scores(test_path, {"Truncated": short})


def test_missing_key_column_is_an_error(tmp_path):
    bad = tmp_path / "test.parquet"
    pd.DataFrame({"chrom": ["1"], "pos": [1]}).to_parquet(bad, index=False)

    with pytest.raises(ValueError, match="missing key column"):
        load.read_variants(bad)


# --------------------------------------------------------------------------
# candidate join
# --------------------------------------------------------------------------


def test_candidate_joins_on_keys_regardless_of_order(published):
    test_path, score_paths = published
    table = load.attach_scores(test_path, score_paths)

    candidate = pd.DataFrame(
        {
            "chrom": ["2", "1", "1"],
            "pos": [300, 200, 100],
            "ref": ["G", "C", "A"],
            "alt": ["A", "T", "G"],
            "score": [-9.0, -8.0, -7.0],
        }
    )
    merged = load.join_candidate(table, candidate, name="mine")

    assert merged.loc[merged.pos == 100, "mine"].item() == pytest.approx(-7.0)
    assert merged.loc[merged.pos == 300, "mine"].item() == pytest.approx(-9.0)
    assert len(merged) == len(table)


def test_candidate_missing_variants_become_null_and_reduce_coverage(published):
    test_path, score_paths = published
    table = load.attach_scores(test_path, score_paths)

    candidate = pd.DataFrame(
        {
            "chrom": ["1"],
            "pos": [100],
            "ref": ["A"],
            "alt": ["G"],
            "score": [-7.0],
        }
    )
    merged = load.join_candidate(table, candidate, name="mine")

    assert merged["mine"].isna().sum() == 2
    assert load.coverage(merged, "mine") == pytest.approx(1 / 3)


def test_duplicate_candidate_keys_are_rejected(published):
    test_path, score_paths = published
    table = load.attach_scores(test_path, score_paths)

    candidate = pd.DataFrame(
        {
            "chrom": ["1", "1"],
            "pos": [100, 100],
            "ref": ["A", "A"],
            "alt": ["G", "G"],
            "score": [-7.0, -6.0],
        }
    )
    with pytest.raises(ValueError, match="duplicate variant key"):
        load.join_candidate(table, candidate, name="mine")
