"""End-to-end test over a benchmark on disk, with a dummy candidate.

Runs the whole path — read the published layout, attach scores by row
position, join a candidate on variant keys, compute metrics — without network
access, so the pipeline is testable independently of the real benchmarks.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from variant_score_bench.compare import build_table, run

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
DUMMY = ROOT / "models" / "dummy" / "generate_scores.py"


@pytest.fixture(scope="module")
def benchmark() -> Path:
    """Generate the example benchmark, so tests never rely on committed data."""
    subprocess.run(
        [sys.executable, str(EXAMPLES / "make_mini_benchmark.py")],
        check=True,
        capture_output=True,
    )
    root = EXAMPLES / "mini_benchmark"
    assert (root / "test.parquet").exists()
    return root


def _dummy(benchmark: Path, tmp_path: Path, mode: str) -> Path:
    out = tmp_path / f"dummy_{mode}.parquet"
    subprocess.run(
        [
            sys.executable,
            str(DUMMY),
            "--variants",
            str(benchmark / "test.parquet"),
            "--mode",
            mode,
            "--out",
            str(out),
        ],
        check=True,
        capture_output=True,
    )
    return out


def test_dummy_scores_have_the_required_columns(benchmark, tmp_path):
    scores = pd.read_parquet(_dummy(benchmark, tmp_path, "constant"))
    assert list(scores.columns) == ["chrom", "pos", "ref", "alt", "score"]
    assert (scores["score"] == 0).all()


def test_candidate_joins_onto_every_benchmark_variant(benchmark, tmp_path):
    table = build_table(
        local_dir=benchmark,
        candidate=_dummy(benchmark, tmp_path, "constant"),
        candidate_name="dummy",
    )
    variants = pd.read_parquet(benchmark / "test.parquet")

    assert len(table) == len(variants)
    assert table["dummy"].notna().all()
    assert {"Baseline-Strong", "Baseline-Weak", "Baseline-Partial"} <= set(
        table.columns
    )


def test_constant_candidate_lands_on_the_floor(benchmark, tmp_path):
    _, result = run(
        local_dir=benchmark,
        models=["Baseline-Strong"],
        candidate=_dummy(benchmark, tmp_path, "constant"),
        candidate_name="dummy",
        n_bootstrap=0,
    )
    by_model = {r.model: r for r in result.results}

    assert by_model["dummy"].auroc == pytest.approx(0.5)
    assert by_model["dummy"].auprc == pytest.approx(
        by_model["dummy"].baseline_auprc, abs=1e-6
    )
    assert by_model["Baseline-Strong"].auprc > by_model["dummy"].auprc


def test_weak_candidate_beats_chance_but_loses_to_the_baseline(benchmark, tmp_path):
    _, result = run(
        local_dir=benchmark,
        models=["Baseline-Strong"],
        candidate=_dummy(benchmark, tmp_path, "partial"),
        candidate_name="dummy",
        reference="Baseline-Strong",
        n_bootstrap=100,
    )
    by_model = {r.model: r for r in result.results}

    assert 0.5 < by_model["dummy"].auroc < by_model["Baseline-Strong"].auroc
    delta, se = result.deltas["dummy"]
    assert delta < 0 and se > 0


def test_intersection_policy_drops_variants_the_partial_baseline_missed(benchmark):
    _, result = run(local_dir=benchmark, n_bootstrap=0)
    variants = pd.read_parquet(benchmark / "test.parquet")
    assert result.n < len(variants)
    assert {r.n for r in result.results} == {result.n}


def test_cli_compare_runs(benchmark, tmp_path):
    out = tmp_path / "results.csv"
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "variant_score_bench.cli",
            "compare",
            "--local-dir",
            str(benchmark),
            "--candidate",
            str(_dummy(benchmark, tmp_path, "constant")),
            "--candidate-name",
            "dummy",
            "--bootstrap",
            "0",
            "--out",
            str(out),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "dummy" in completed.stdout
    assert out.exists()
    assert "auprc" in pd.read_csv(out).columns
