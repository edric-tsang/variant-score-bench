# variant-score-bench

A benchmark harness for comparing variant scores against the publicly released
GPN-Star scores.

## What it does

Each benchmark dataset released with GPN-Star is a Hugging Face dataset
repository laid out as:

```
test.parquet                  chrom, pos, ref, alt, label, ...
predictions/GPN-Star-V100.parquet   a single `score` column
predictions/CADD.parquet            a single `score` column
predictions/Evo2_40B.parquet        ...
```

The prediction files hold scores alone. Each is joined to `test.parquet` by row
position, attaching the variant keys, so that every score is identified by the
variant it describes. A candidate model's scores are then aligned on those same
keys, which is what makes the two sets of scores comparable.

## Usage

```bash
variant-score-bench list                      # registered benchmark datasets
variant-score-bench models clinvar            # models with published scores
variant-score-bench fetch clinvar --models GPN-Star-V100 CADD

variant-score-bench compare clinvar \
    --models GPN-Star-V100 CADD Evo2_40B \
    --candidate my_scores.parquet \
    --reference GPN-Star-V100
```

```python
from variant_score_bench.compare import run

table, result = run(
    "clinvar",
    models=["GPN-Star-V100", "CADD"],
    candidate="my_scores.parquet",
    reference="GPN-Star-V100",
)
print(result.to_frame())
```

`my_scores.parquet` must contain `chrom`, `pos`, `ref`, `alt` and `score`; see
`models/dummy/README.md` for the full contract.

## Metrics

AUPRC is the primary metric, matching the published analysis, with AUROC
alongside it. Standard errors come from 1,000 stratified bootstrap resamples,
which preserve the positive and negative counts.

`--reference MODEL` adds paired differences in AUPRC against that model,
computed on shared resamples, so the standard error is on the difference
rather than on either model separately.

`rank_agreement(table, a, b)` reports Spearman correlation and top-1% overlap
between two models — low agreement with comparable performance indicates the
models carry different information.

## Missing scores

Not every model scores every variant. `--policy intersection` (the default)
evaluates all models on the variants all of them scored, which is how the
published figures are computed and the only setting under which the numbers
are comparable. `--policy pairwise` evaluates each model on whatever it
scored, so n differs between models. Per-model coverage is reported either
way.

## Trying it without a model

```bash
python examples/make_mini_benchmark.py
python models/dummy/generate_scores.py \
    --variants examples/mini_benchmark/test.parquet --out dummy.parquet
variant-score-bench compare --local-dir examples/mini_benchmark --candidate dummy.parquet
```

The example benchmark is synthetic and laid out exactly as the published ones,
so the whole pipeline runs offline.

## Score direction

The published prediction files use a uniform convention: **lower = more
deleterious**. The authors' pipeline enforces this by negating CADD and the
conservation tracks on export. Two columns are exceptions, stored with higher =
more deleterious: `AlphaMissense` and `GPN-Star-V100_AF_adjusted`. Use
`variant-score-bench.higher_is_deleterious(model)` rather than assuming.

## Alignment

The published prediction files carry no keys, so their correspondence to the
variant table is positional. `attach_scores` therefore checks row counts and
raises `RowCountMismatchError` rather than risk associating scores with the
wrong variants. Attach scores before any filtering or reordering of the variant
table.

Candidate scores are joined on the variant keys instead, so they need not be
ordered to match. Variants a candidate did not score become null;
`coverage(table, model)` reports the fraction scored.

## Install

```bash
pip install -e ".[dev]"
pytest
```

## Container

The image carries the harness and its dependencies, so no local Python
environment is needed. It is published to GitHub Packages on every push to
`main`, and tagged on release.

```bash
# build locally, or pull once the workflow has published it
docker build -t variant-score-bench .
docker pull ghcr.io/<owner>/variant-score-bench:latest

docker run --rm \
    -v "$PWD:/work" \
    -v vsb-cache:/cache/huggingface \
    variant-score-bench \
    compare clinvar --models GPN-Star-V100 CADD \
        --candidate my_scores.parquet --reference GPN-Star-V100
```

`/work` is the working directory inside the container, so mount the directory
holding your score file and refer to it by name. The named volume persists
downloaded benchmarks between runs.

The helper scripts live at `/app` and are run by overriding the entrypoint:

```bash
docker run --rm -v "$PWD:/work" --entrypoint python variant-score-bench \
    /app/examples/make_mini_benchmark.py --out-dir .
```
