"""Command-line interface for benchmark discovery and retrieval."""

from __future__ import annotations

import argparse
import sys

from . import hub, registry


def _cmd_list(args: argparse.Namespace) -> int:
    for benchmark in registry.list_benchmarks():
        print(f"{benchmark.name:<28} {benchmark.repo_id:<40} {benchmark.description}")
    return 0


def _cmd_models(args: argparse.Namespace) -> int:
    contents = hub.discover(args.dataset, revision=args.revision)
    print(f"{contents.benchmark.repo_id} @ {contents.revision}")
    print(f"  variants: {contents.test_file}")
    print(f"  models ({len(contents.models)}):")
    for model in contents.models:
        direction = "higher" if registry.higher_is_deleterious(model) else "lower"
        print(f"    {model:<32} {direction} = more deleterious")
    return 0


def _cmd_fetch(args: argparse.Namespace) -> int:
    contents = hub.discover(args.dataset, revision=args.revision)
    test_path, score_paths = hub.fetch(
        contents, models=args.models, cache_dir=args.cache_dir
    )
    print(f"variants: {test_path}")
    for model, path in sorted(score_paths.items()):
        print(f"{model}: {path}")
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    from .compare import run

    table, result = run(
        args.dataset,
        local_dir=args.local_dir,
        models=args.models,
        candidate=args.candidate,
        candidate_name=args.candidate_name,
        reference=args.reference,
        label_column=args.label_column,
        positive=args.positive,
        policy=args.policy,
        n_bootstrap=args.bootstrap,
        seed=args.seed,
        revision=args.revision,
        cache_dir=args.cache_dir,
    )

    frame = result.to_frame()
    print(frame.to_string(index=False))
    print(
        f"\nevaluated on {result.n} variants "
        f"({result.n_positive} positive, {result.n_negative} negative); "
        f"policy={args.policy}"
    )
    if result.results:
        print(f"AUPRC of an uninformative score: {result.results[0].baseline_auprc:.4f}")

    if args.out:
        frame.to_csv(args.out, index=False)
        print(f"results written to {args.out}")
    if args.table_out:
        table.to_parquet(args.table_out, index=False)
        print(f"scored table written to {args.table_out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="variant-score-bench",
        description="Compare variant scores against published benchmark scores.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="list registered benchmark datasets")
    p_list.set_defaults(func=_cmd_list)

    p_models = sub.add_parser(
        "models", help="list models with published scores for a dataset"
    )
    p_models.add_argument("dataset", help="benchmark name, alias, or owner/repo")
    p_models.add_argument("--revision", default="main")
    p_models.set_defaults(func=_cmd_models)

    p_fetch = sub.add_parser("fetch", help="download the variant table and scores")
    p_fetch.add_argument("dataset", help="benchmark name, alias, or owner/repo")
    p_fetch.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="models to fetch (default: all published)",
    )
    p_fetch.add_argument("--revision", default="main")
    p_fetch.add_argument("--cache-dir", default=None)
    p_fetch.set_defaults(func=_cmd_fetch)

    p_cmp = sub.add_parser("compare", help="compare model scores on a benchmark")
    p_cmp.add_argument(
        "dataset",
        nargs="?",
        default=None,
        help="benchmark name, alias, or owner/repo",
    )
    p_cmp.add_argument(
        "--local-dir",
        default=None,
        help="benchmark already on disk, laid out as published",
    )
    p_cmp.add_argument("--models", nargs="+", default=None)
    p_cmp.add_argument("--candidate", default=None, help="your scores (parquet)")
    p_cmp.add_argument("--candidate-name", default="candidate")
    p_cmp.add_argument(
        "--reference",
        default=None,
        help="model to compute paired AUPRC differences against",
    )
    p_cmp.add_argument("--label-column", default="label")
    p_cmp.add_argument(
        "--positive", default=None, help="label value denoting the positive class"
    )
    p_cmp.add_argument(
        "--policy", choices=["intersection", "pairwise"], default="intersection"
    )
    p_cmp.add_argument("--bootstrap", type=int, default=1000)
    p_cmp.add_argument("--seed", type=int, default=0)
    p_cmp.add_argument("--revision", default="main")
    p_cmp.add_argument("--cache-dir", default=None)
    p_cmp.add_argument("--out", default=None, help="write results to CSV")
    p_cmp.add_argument(
        "--table-out", default=None, help="write the scored table to parquet"
    )
    p_cmp.set_defaults(func=_cmd_compare)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (registry.UnknownBenchmarkError, hub.BenchmarkLayoutError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
