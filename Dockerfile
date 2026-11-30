# Vector Desk AI: the app in a container. Ollama stays outside (see docker-compose.yaml).
FROM python:3.11-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app

# silero-vad pulls in torch. The CPU-only wheel keeps the image small on any architecture
# (on x86_64, PyPI's default torch would drag in ~2 GB of CUDA).
RUN uv pip install --system --no-cache torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt requirements-dev.txt ./
RUN uv pip install --system --no-cache -r requirements-dev.txt

# The app user owns /app so `docker compose watch` can sync edits in.
RUN useradd --create-home app && mkdir -p /data /home/app/.anki_vector \
    && chown app:app /app /data /home/app/.anki_vector
USER app

COPY --chown=app:app app.py pyproject.toml ./
COPY --chown=app:app src/ src/
COPY --chown=app:app prompts/ prompts/
COPY --chown=app:app web/ web/
COPY --chown=app:app tests/ tests/
COPY --chown=app:app evals/ evals/
COPY --chown=app:app scripts/ scripts/

ENV PYTHONUNBUFFERED=1 \
    VECTOR_IN_DOCKER=1 \
    VECTOR_BIND=0.0.0.0 \
    VECTOR_DATA_DIR=/data \
    OLLAMA_HOST=http://host.docker.internal:11434

EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=60s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/state')"

CMD ["python", "app.py"]
