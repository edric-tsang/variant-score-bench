# Execution environment for the variant-score-bench harness.
#
# Pinning the environment is the point: a difference between two runs should
# come from the scores being compared, not from a library version.

FROM python:3.12-slim

# Hugging Face downloads land here; mount a volume to persist them between
# runs rather than re-downloading each benchmark.
ENV HF_HOME=/cache/huggingface \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Dependency metadata first, so the dependency layer is cached independently
# of the source.
COPY pyproject.toml README.md ./
COPY src ./src

RUN pip install --no-cache-dir . \
    && mkdir -p /cache/huggingface /work

# Scripts that are not part of the installed package but are useful inside
# the image: the dummy model and the example benchmark generator.
COPY models ./models
COPY examples ./examples

# Run as an unprivileged user; /work is where results are written.
RUN useradd --create-home --uid 1000 vsbench \
    && chown -R vsbench:vsbench /cache /work
USER vsbench
WORKDIR /work

ENTRYPOINT ["variant-score-bench"]
CMD ["--help"]
