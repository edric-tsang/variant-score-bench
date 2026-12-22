# Dummy model

A stand-in for a real model, so the candidate side of the harness can be
exercised before any model exists.

## The candidate contract

Any model's scores enter the harness as a parquet file with these columns:

| column | meaning |
|---|---|
| `chrom` | chromosome, matching the benchmark's naming (`1`, not `chr1`) |
| `pos` | 1-based position, as in the benchmark's `test.parquet` |
| `ref` | reference allele |
| `alt` | alternate allele |
| `score` | the model's score for that variant |

Nothing else is required. Rows may be in any order and may cover a subset of
the benchmark — the join is on the four keys, and unscored variants are
reported as reduced coverage rather than silently dropped.

Scores are assumed to follow the published convention, **lower = more
deleterious**. If yours run the other way, negate them or register the model
name in `variant_score_bench.registry.HIGHER_IS_DELETERIOUS`.

## Generating dummy scores

```bash
# for a benchmark already on disk
python generate_scores.py --variants examples/mini_benchmark/test.parquet \
    --mode constant --out dummy.parquet

# for a published benchmark, fetched from the Hub
python generate_scores.py --dataset clinvar --mode random --out dummy.parquet
```

| mode | behaviour |
|---|---|
| `constant` | every variant scores 0 |
| `random` | seeded standard normal |
| `partial` | a weak label-derived signal, for checking the harness detects better-than-chance performance |

`constant` is the useful one as a floor. An uninformative score must produce
AUROC 0.5 and an AUPRC equal to the positive-class proportion; if the harness
reports anything else, the harness is wrong. `partial` reads labels and is a
diagnostic for the harness, never a model.
