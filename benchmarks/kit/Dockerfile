# Reproducible environment for benchmarks/kit/run.sh.
#
# Build (from the repo root):
#   docker build -f benchmarks/kit/Dockerfile -t nomem-bench .
#
# Run the free suite:
#   docker run --rm -v nomem-bench-data:/app/benchmarks/data nomem-bench
#
# Run the paid answer-accuracy stage too (needs an API key and costs money,
# see kit/README.md#cost):
#   docker run --rm -e OPENAI_API_KEY -v nomem-bench-data:/app/benchmarks/data \
#     nomem-bench --qa --i-understand-the-cost
#
# The named volume caches the fetched datasets across runs.
FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml README.md CHANGELOG.md LICENSE ./
COPY nomem ./nomem
RUN pip install --no-cache-dir ".[embed,openai,anthropic]"

COPY benchmarks ./benchmarks

RUN chmod +x benchmarks/kit/run.sh benchmarks/kit/fetch_data.sh

ENTRYPOINT ["benchmarks/kit/run.sh"]
