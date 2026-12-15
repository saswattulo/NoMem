# syntax=docker/dockerfile:1
FROM python:3.12-slim AS build

WORKDIR /src
COPY pyproject.toml README.md LICENSE ./
COPY nomem ./nomem
RUN pip install --no-cache-dir --prefix=/install ".[all]"

FROM python:3.12-slim

LABEL org.opencontainers.image.source="https://github.com/saswattulo/NoMem" \
      org.opencontainers.image.description="NoMem: LLM-free memory for agents (HTTP API + MCP server)" \
      org.opencontainers.image.licenses="Apache-2.0"

RUN useradd --create-home --uid 1000 nomem
COPY --from=build /install /usr/local

RUN mkdir -p /data && chown nomem:nomem /data
WORKDIR /data
VOLUME ["/data"]
ENV NOMEM_DB=/data/nomem.db \
    PYTHONUNBUFFERED=1
EXPOSE 8420

USER nomem
ENTRYPOINT ["nomem"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8420"]
