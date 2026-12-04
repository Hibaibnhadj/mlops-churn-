"""
pipeline_prefect.py
Orchestration du pipeline ML (Churn Modelling) avec Prefect.

Exemples :
    python pipeline_prefect.py --flow all
    python pipeline_prefect.py --flow train        (ou --flow entrainement)
    python pipeline_prefect.py --flow evaluate
    python pipeline_prefect.py --flow code
    python pipeline_prefect.py --flow api
    python pipeline_prefect.py --flow cd
"""

import argparse
import os
import subprocess  # nosec B404
import sys

from prefect import flow, get_run_logger, task
from prefect.cache_policies import NO_CACHE

from model_pipeline import (
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
)

DATA_PATH = "Churn_Modelling.csv"
MODEL_PATH = "classifier.joblib"

# ===== Docker (atelier 6) : À MODIFIER avec vos informations =====
DOCKERHUB_USER = "hibabelhadj"
IMAGE_NAME = "hiba_ibnhadj_4das16_mlops"
CONTAINER_NAME = "churn-api"

# Seuls les fichiers du projet sont analysés (qualité / sécurité)
PROJECT_FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py", "app.py"]


def run_command(cmd):
    """Exécute une commande et fait échouer la tâche en cas d'erreur."""
    logger = get_run_logger()
    logger.info("Commande : %s", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True)  # nosec B603
    if result.stdout:
        logger.info(result.stdout)
    if result.returncode != 0:
        logger.error(result.stderr)
        raise RuntimeError(f"Échec de la commande : {' '.join(cmd)}")


# ===================== TÂCHES : GIT (étape 06) =====================
@task(name="Récupérer le projet (git pull)")
def git_pull_task():
    logger = get_run_logger()
    if not os.path.isdir(".git"):
        logger.warning("Pas de dépôt git ici : étape ignorée.")
        return
    run_command(["git", "pull"])


# ===================== TÂCHES : CODE (étape 04) =====================
@task(name="Installer les dépendances", retries=1)
def install_dependencies_task():
    run_command(
        [sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"]
    )


@task(name="Formatage du code")
def format_code_task():
    run_command([sys.executable, "-m", "black", *PROJECT_FILES])


@task(name="Qualité du code")
def quality_code_task():
    run_command(
        [sys.executable, "-m", "flake8", "--max-line-length=100", *PROJECT_FILES]
    )


@task(name="Sécurité du code")
def security_code_task():
    run_command([sys.executable, "-m", "bandit", "-ll", *PROJECT_FILES])


@task(name="Tests unitaires")
def unit_tests_task():
    run_command([sys.executable, "-m", "pytest", "tests/", "-v"])


# ===================== TÂCHES : DONNÉES / MODÈLE =====================
@task(name="Préparation des données", cache_policy=NO_CACHE)
def prepare_data_task(csv_path=DATA_PATH):
    X_train, X_test, y_train, y_test = prepare_data(csv_path)
    get_run_logger().info(
        "Données prêtes : train=%s, test=%s", X_train.shape, X_test.shape
    )
    return X_train, X_test, y_train, y_test


@task(name="Entraînement du modèle", cache_policy=NO_CACHE)
def train_model_task(X_train, y_train):
    return train_model(X_train, y_train)


@task(name="Sauvegarder le modèle", cache_policy=NO_CACHE)
def save_model_task(model, path=MODEL_PATH):
    save_model(model, path)


@task(name="Charger le modèle", cache_policy=NO_CACHE)
def load_model_task(path=MODEL_PATH):
    return load_model(path)


@task(name="Évaluer le modèle", cache_policy=NO_CACHE)
def evaluate_model_task(model, X_test, y_test):
    accuracy = evaluate_model(model, X_test, y_test)
    get_run_logger().info("Accuracy : %.2f%%", accuracy * 100)
    return accuracy


@task(name="Prédiction", cache_policy=NO_CACHE)
def predict_task(model, X_test, n_rows=5):
    predictions = model.predict(X_test.head(n_rows))
    get_run_logger().info(
        "Prédictions (%d premiers clients) : %s", n_rows, predictions.tolist()
    )
    return predictions


# ===================== TÂCHE : API (atelier 4) =====================
@task(name="Lancer l'API FastAPI")
def run_api_task(host="0.0.0.0", port=8000):  # nosec B104
    logger = get_run_logger()
    logger.info("API sur http://127.0.0.1:%d/docs (Ctrl+C pour arrêter)", port)
    subprocess.run(  # nosec B603
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app:app",
            "--reload",
            "--host",
            host,
            "--port",
            str(port),
        ],
        check=True,
    )


# ===================== TÂCHES : DOCKER (atelier 6) =====================
@task(name="Construire l'image Docker")
def docker_build_task():
    run_command(["docker", "build", "-t", IMAGE_NAME, "."])


@task(name="Pousser l'image sur Docker Hub")
def docker_push_task():
    remote_image = f"{DOCKERHUB_USER}/{IMAGE_NAME}:latest"
    run_command(["docker", "tag", IMAGE_NAME, remote_image])
    run_command(["docker", "push", remote_image])


@task(name="Lancer le conteneur")
def docker_run_task(port=8000):
    # Supprime l'ancien conteneur s'il existe (pas d'erreur sinon)
    subprocess.run(  # nosec B603 B607
        ["docker", "rm", "-f", CONTAINER_NAME], capture_output=True
    )
    run_command(
        [
            "docker",
            "run",
            "-d",
            "--name",
            CONTAINER_NAME,
            "-p",
            f"{port}:8000",
            IMAGE_NAME,
        ]
    )
    get_run_logger().info(
        "Conteneur lancé : http://127.0.0.1:%d/docs et http://127.0.0.1:%d/ui",
        port,
        port,
    )


# ============================ FLOWS ============================
@flow(name="code")
def code_flow():
    install_dependencies_task()
    format_code_task()
    quality_code_task()
    security_code_task()
    unit_tests_task()


@flow(name="train")
def train_flow():
    X_train, X_test, y_train, y_test = prepare_data_task()
    model = train_model_task(X_train, y_train)
    save_model_task(model)


@flow(name="evaluate")
def evaluate_flow():
    X_train, X_test, y_train, y_test = prepare_data_task()
    model = load_model_task()
    evaluate_model_task(model, X_test, y_test)


@flow(name="all")
def all_flow():
    git_pull_task()  # étape 06 : récupération du projet
    code_flow()  # étape 04 : vérifications du code avant les données
    X_train, X_test, y_train, y_test = prepare_data_task()  # 2
    model = train_model_task(X_train, y_train)  # 3
    save_model_task(model)  # 4
    evaluate_model_task(model, X_test, y_test)  # 6
    predict_task(model, X_test)


@flow(name="api")
def api_flow():
    run_api_task()


@flow(name="cd")
def cd_flow():
    """Déploiement continu : build -> push -> run."""
    docker_build_task()
    docker_push_task()
    docker_run_task()


FLOWS = {
    "all": all_flow,
    "train": train_flow,
    "entrainement": train_flow,
    "evaluate": evaluate_flow,
    "code": code_flow,
    "api": api_flow,
    "cd": cd_flow,
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline Prefect - Churn Modelling")
    parser.add_argument("--flow", choices=list(FLOWS), default="all")
    args = parser.parse_args()
    FLOWS[args.flow]()
