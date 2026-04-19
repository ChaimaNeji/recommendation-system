# ── Étape 3 : Image Docker ──────────────────────────────────────────────────
FROM python:3.11-slim

# Métadonnées
LABEL maintainer="equipe-reco"
LABEL description="Système de recommandation KNN — FastAPI"

# Variables d'environnement
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DATA_PATH=/app/data/ratings.csv

WORKDIR /app

# Dépendances système (numpy / scipy ont besoin de gcc)
RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

# Dépendances Python
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Code source + données
COPY app/    ./app/
COPY data/   ./data/

# Port exposé
EXPOSE 8000

# Lancement
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
