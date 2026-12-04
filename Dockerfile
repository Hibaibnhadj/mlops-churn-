# Image légère : Python 3.12 (même version que le venv WSL)
FROM python:3.12-slim

# Pas de fichiers .pyc, logs affichés directement
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# 1) Dépendances d'abord (mise en cache Docker si le code change)
COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt

# 2) Seulement les fichiers nécessaires à l'API
COPY app.py model_pipeline.py ui.html classifier.joblib Churn_Modelling.csv ./

EXPOSE 8000

# 3) Lancement du web service FastAPI
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
