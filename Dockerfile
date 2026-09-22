# Multi-stage build: wheels are compiled in the builder, and only the installed
# packages are copied into the final image. This keeps the runtime image small
# and free of build tooling.
FROM python:3.11-slim AS builder

WORKDIR /build
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt


FROM python:3.11-slim

# Run as a non-root user. Containers that run as root are a standard audit
# finding, and nothing here needs those privileges.
RUN useradd --create-home --uid 1000 appuser

WORKDIR /app
COPY --from=builder /install /usr/local
COPY app/ ./app/
COPY scripts/ ./scripts/
COPY eval/ ./eval/

# The index is a volume, not part of the image: it is data, it changes on its
# own schedule, and baking it in would make the image huge and stale.
RUN mkdir -p /app/data && chown -R appuser:appuser /app
USER appuser

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    INDEX_PATH=/app/data/index.npz

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,sys; \
    sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health').status==200 else 1)"

CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
