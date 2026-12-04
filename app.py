"""
app.py
Service REST (FastAPI) exposant la prédiction du churn client.

Lancement :
    uvicorn app:app --reload --host 0.0.0.0 --port 8000
Documentation interactive :
    http://127.0.0.1:8000/docs
Interface web :
    http://127.0.0.1:8000/ui
"""

from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from model_pipeline import load_model, predict, prepare_data, save_model, train_model

MODEL_PATH = "classifier.joblib"
DATA_PATH = "Churn_Modelling.csv"
UI_PATH = Path(__file__).parent / "ui.html"

app = FastAPI(
    title="API Churn Modelling",
    description="Prédit si un client de la banque va partir (churn).",
    version="1.0",
)

_model = None


def get_model():
    """Charge le modèle depuis le disque (une seule fois)."""
    global _model
    if _model is None:
        try:
            _model = load_model(MODEL_PATH)
        except FileNotFoundError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
    return _model


class Customer(BaseModel):
    """Caractéristiques d'un client (mêmes colonnes que l'entraînement)."""

    CreditScore: int = Field(..., ge=300, le=900, examples=[619])
    Gender: Literal["Male", "Female"] = Field(..., examples=["Female"])
    Age: int = Field(..., ge=18, le=100, examples=[42])
    Tenure: int = Field(..., ge=0, le=10, examples=[2])
    Balance: float = Field(..., ge=0, examples=[0.0])
    NumOfProducts: int = Field(..., ge=1, le=4, examples=[1])
    HasCrCard: int = Field(..., ge=0, le=1, examples=[1])
    IsActiveMember: int = Field(..., ge=0, le=1, examples=[1])
    EstimatedSalary: float = Field(..., ge=0, examples=[101348.88])


class RetrainParams(BaseModel):
    """Hyperparamètres pour le réentraînement (perspective /retrain)."""

    n_estimators: int = Field(100, gt=0, le=1000, examples=[200])
    random_state: int = Field(42, examples=[42])


@app.get("/")
def home():
    return {"message": "API Churn Modelling - voir /docs ou /ui"}


@app.get("/ui", response_class=HTMLResponse)
def web_interface():
    """Interface web pour tester la prédiction (bonus Excellence)."""
    return UI_PATH.read_text(encoding="utf-8")


@app.post("/predict")
def predict_churn(customer: Customer):
    """Prédit le churn pour un client."""
    model = get_model()
    try:
        return predict(model, customer.model_dump())
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(
            status_code=500, detail=f"Erreur de prédiction : {error}"
        ) from error


@app.post("/retrain")
def retrain(params: RetrainParams):
    """Réentraîne le modèle avec de nouveaux hyperparamètres (bonus)."""
    global _model
    try:
        X_train, X_test, y_train, y_test = prepare_data(DATA_PATH)
        model = train_model(
            X_train,
            y_train,
            n_estimators=params.n_estimators,
            random_state=params.random_state,
        )
        accuracy = float(model.score(X_test, y_test))
        save_model(model, MODEL_PATH)
        _model = model
    except (FileNotFoundError, ValueError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return {
        "message": "Modèle réentraîné et sauvegardé",
        "n_estimators": params.n_estimators,
        "accuracy": round(accuracy, 4),
    }
