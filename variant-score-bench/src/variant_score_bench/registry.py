"""Registry of published benchmark datasets and score conventions.

Each benchmark released with GPN-Star is a Hugging Face dataset repository
containing:

  test.parquet            variant table: chrom, pos, ref, alt, label, ...
  predictions/<MODEL>.parquet   a single `score` column, one row per variant,
                                in the same row order as test.parquet

Score direction
---------------
The published prediction files use a uniform convention: lower scores indicate
greater predicted deleteriousness. This holds for the language-model
log-likelihood ratios and is enforced for the other methods by the authors'
pipeline, which negates CADD and the conservation tracks on export.

Two columns are exceptions and are stored with higher = more deleterious.
They are listed in HIGHER_IS_DELETERIOUS.
"""

from __future__ import annotations

from dataclasses import dataclass

#: Hugging Face organisation publishing the GPN-Star benchmarks.
DEFAULT_NAMESPACE = "songlab"

#: Path within a benchmark repository holding the variant table.
TEST_FILE = "test.parquet"

#: Directory within a benchmark repository holding per-model score files.
PREDICTIONS_DIR = "predictions"

#: Prediction columns stored with higher = more deleterious. Every other
#: published column uses lower = more deleterious.
HIGHER_IS_DELETERIOUS = frozenset(
    {
        "AlphaMissense",
        "GPN-Star-V100_AF_adjusted",
    }
)


@dataclass(frozen=True)
class Benchmark:
    """A published benchmark dataset."""

    #: Short name used in queries, e.g. "clinvar".
    name: str
    #: Hugging Face repository id, e.g. "songlab/clinvar_vs_benign".
    repo_id: str
    #: One-line description of the discrimination task.
    description: str


#: Benchmarks released alongside GPN-Star. Aliases are resolved by `resolve`.
BENCHMARKS: tuple[Benchmark, ...] = (
    Benchmark(
        name="clinvar_vs_benign",
        repo_id="songlab/clinvar_vs_benign",
        description="ClinVar pathogenic vs. benign missense variants",
    ),
    Benchmark(
        name="cosmic",
        repo_id="songlab/cosmic",
        description="Frequent COSMIC vs. common gnomAD missense variants",
    ),
    Benchmark(
        name="omim_traitgym",
        repo_id="songlab/omim_traitgym",
        description="OMIM pathogenic Mendelian regulatory vs. common variants",
    ),
    Benchmark(
        name="ukb_finemapped_coding",
        repo_id="songlab/ukb_finemapped_coding",
        description="UK Biobank fine-mapped coding variants",
    ),
    Benchmark(
        name="ukb_finemapped_nc_traitgym",
        repo_id="songlab/ukb_finemapped_nc_traitgym",
        description="UK Biobank fine-mapped non-coding variants",
    ),
    Benchmark(
        name="gnomad_balanced",
        repo_id="songlab/gnomad_balanced",
        description="gnomAD common vs. rare variants, balanced",
    ),
)

#: Convenience aliases accepted in place of the canonical name.
ALIASES: dict[str, str] = {
    "clinvar": "clinvar_vs_benign",
    "omim": "omim_traitgym",
    "ukb_coding": "ukb_finemapped_coding",
    "ukb_noncoding": "ukb_finemapped_nc_traitgym",
    "ukb_nc": "ukb_finemapped_nc_traitgym",
    "gnomad": "gnomad_balanced",
}

_BY_NAME = {b.name: b for b in BENCHMARKS}


class UnknownBenchmarkError(KeyError):
    """Raised when a benchmark name cannot be resolved."""


def resolve(name: str) -> Benchmark:
    """Resolve a benchmark name or alias to a :class:`Benchmark`.

    Matching is case-insensitive and tolerates hyphens in place of
    underscores. A fully qualified ``owner/repo`` string is accepted as-is,
    which allows benchmarks outside the registry to be used.
    """
    raw = name.strip()
    if "/" in raw:
        return Benchmark(
            name=raw.split("/", 1)[1],
            repo_id=raw,
            description="User-specified repository",
        )

    key = raw.lower().replace("-", "_")
    key = ALIASES.get(key, key)
    try:
        return _BY_NAME[key]
    except KeyError:
        known = ", ".join(sorted(_BY_NAME) + sorted(ALIASES))
        raise UnknownBenchmarkError(
            f"unknown benchmark {name!r}; known names: {known}"
        ) from None


def list_benchmarks() -> tuple[Benchmark, ...]:
    """Return every registered benchmark."""
    return BENCHMARKS


def higher_is_deleterious(model: str) -> bool:
    """Whether larger values of ``model``'s score mean more deleterious.

    Unknown models default to ``False``, matching the convention used by the
    published prediction files.
    """
    return model in HIGHER_IS_DELETERIOUS
