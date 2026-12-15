# syntax=docker/dockerfile:1
# Image de l'API de scoring : FastAPI + modèle CatBoost exporté (artifacts/model).
#   docker build -t home-credit-scoring-api .
#   docker run -p 8000:8000 home-credit-scoring-api      -> http://127.0.0.1:8000/docs
FROM python:3.13-slim

COPY --from=ghcr.io/astral-sh/uv:0.9.8 /uv /uvx /bin/

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# 1) Dépendances de l'API seulement (pas de MLflow, XGBoost, Streamlit...).
#    Couche mise en cache tant que pyproject.toml / uv.lock ne changent pas.
COPY pyproject.toml uv.lock .python-version ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-default-groups --no-install-project

# 2) Code, modèle et échantillon de démonstration (2 000 clients, utilisé quand la base complète
#    n'est pas montée : déploiement cloud ; docker compose monte la base complète dans /data)
COPY api/ api/
COPY artifacts/model/ artifacts/model/
COPY artifacts/demo/ artifacts/demo/

# 3) Utilisateur non root ; logs/ accueille le journal des prédictions (volume conseillé)
RUN useradd --create-home --uid 1000 app && mkdir -p /app/logs && chown app:app /app/logs
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
