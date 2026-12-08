# Dockerfile
# Image for the LogPulse dashboard only. It holds the code and NO data.
# The pipeline runs on your machine first (python -m src.day1.run_day1, python -m src.day2.run_day2),
# then docker-compose.yml mounts data/processed into the container read only.
#
# Build and run:  docker compose up --build      (dashboard at http://localhost:8501)

# Python 3.12, the same version we develop and train on. We first planned 3.11, but numpy 2.5
# (pinned in requirements-app.txt so the saved Forecaster model loads safely) needs 3.12.
ARG PYTHON_VERSION=3.12
FROM python:${PYTHON_VERSION}-slim

# No .pyc files (the code folders are read only for the app user), log output straight to docker logs,
# no pip cache in the image, and no usage statistics sent by Streamlit (the data stays on premise).
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

# Install the slim dependencies first, so Docker can reuse this layer when only the code changes.
COPY requirements-app.txt .
RUN pip install -r requirements-app.txt

# Copy only what the dashboard needs. data/ is never copied (see .dockerignore).
COPY app/ app/
COPY src/ src/
COPY config/ config/
COPY docs/ docs/

# Run as a normal user, not root.
# data/processed is created empty here, so without the volume the app shows
# "Run the Day 1 pipeline first" instead of crashing. docs/ is writable because reports are saved there.
RUN useradd --create-home --uid 1000 logpulse \
    && mkdir -p /app/data/processed \
    && chown -R logpulse:logpulse /app/data /app/docs
USER logpulse

EXPOSE 8501

# Streamlit answers "ok" on this path when it is up. slim has no curl, so we use Python.
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=4)" || exit 1

CMD ["streamlit", "run", "app/Home.py", "--server.port", "8501", "--server.address", "0.0.0.0", "--server.headless", "true"]
