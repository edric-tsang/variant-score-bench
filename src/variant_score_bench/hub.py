"""Discovery and retrieval of published benchmark files from Hugging Face.

This module answers two questions without downloading score data:

  * which benchmark files exist in a repository, and
  * which models have published scores for that benchmark,

and then fetches only the files asked for.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from huggingface_hub import hf_hub_download, list_repo_files

from .registry import PREDICTIONS_DIR, TEST_FILE, Benchmark, resolve

_PREDICTION_RE = re.compile(
    rf"^{re.escape(PREDICTIONS_DIR)}/(?P<model>.+)\.parquet$"
)


class BenchmarkLayoutError(RuntimeError):
    """Raised when a repository does not have the expected benchmark layout."""


@dataclass(frozen=True)
class BenchmarkContents:
    """What a benchmark repository publishes."""

    benchmark: Benchmark
    #: Repository-relative path of the variant table.
    test_file: str
    #: Model name -> repository-relative path of its score file.
    predictions: dict[str, str] = field(default_factory=dict)
    #: Repository revision these paths were listed at.
    revision: str = "main"

    @property
    def models(self) -> list[str]:
        """Model names with published scores, sorted."""
        return sorted(self.predictions)


def discover(
    name: str,
    *,
    revision: str = "main",
    token: str | None = None,
) -> BenchmarkContents:
    """List the benchmark files published for ``name``.

    Parameters
    ----------
    name:
        Benchmark name, alias, or a fully qualified ``owner/repo``.
    revision:
        Branch, tag or commit to inspect. Pin this for reproducible runs.
    token:
        Hugging Face token, for private or gated repositories.

    Raises
    ------
    BenchmarkLayoutError
        If the repository has no ``test.parquet``.
    """
    benchmark = resolve(name)
    files = list_repo_files(
        benchmark.repo_id,
        repo_type="dataset",
        revision=revision,
        token=token,
    )

    if TEST_FILE not in files:
        raise BenchmarkLayoutError(
            f"{benchmark.repo_id} has no {TEST_FILE}; "
            "it does not follow the published benchmark layout"
        )

    predictions = {}
    for path in files:
        match = _PREDICTION_RE.match(path)
        if match:
            predictions[match.group("model")] = path

    return BenchmarkContents(
        benchmark=benchmark,
        test_file=TEST_FILE,
        predictions=predictions,
        revision=revision,
    )


def fetch(
    contents: BenchmarkContents,
    *,
    models: list[str] | None = None,
    cache_dir: str | Path | None = None,
    token: str | None = None,
) -> tuple[Path, dict[str, Path]]:
    """Download the variant table and the requested model score files.

    Parameters
    ----------
    contents:
        Result of :func:`discover`.
    models:
        Model names to fetch. ``None`` fetches every published model.

    Returns
    -------
    (test_path, {model: score_path})

    Raises
    ------
    KeyError
        If a requested model has no published scores for this benchmark.
    """
    wanted = contents.models if models is None else list(models)
    missing = [m for m in wanted if m not in contents.predictions]
    if missing:
        raise KeyError(
            f"no published scores for {missing} in "
            f"{contents.benchmark.repo_id}; available: {contents.models}"
        )

    def _download(path: str) -> Path:
        return Path(
            hf_hub_download(
                contents.benchmark.repo_id,
                path,
                repo_type="dataset",
                revision=contents.revision,
                cache_dir=str(cache_dir) if cache_dir else None,
                token=token,
            )
        )

    test_path = _download(contents.test_file)
    score_paths = {model: _download(contents.predictions[model]) for model in wanted}
    return test_path, score_paths
