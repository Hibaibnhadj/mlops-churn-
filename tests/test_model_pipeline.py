"""Tests unitaires du pipeline (lancer avec : python -m pytest tests/ -v)."""

import pytest

from model_pipeline import evaluate_model, prepare_data, train_model

DATA_PATH = "Churn_Modelling.csv"


def test_prepare_data_shapes():
    X_train, X_test, y_train, y_test = prepare_data(DATA_PATH)
    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)
    assert "Exited" not in X_train.columns


def test_prepare_data_missing_file():
    with pytest.raises(FileNotFoundError):
        prepare_data("fichier_inexistant.csv")


def test_train_and_evaluate():
    X_train, X_test, y_train, y_test = prepare_data(DATA_PATH)
    model = train_model(X_train, y_train, n_estimators=10)
    accuracy = evaluate_model(model, X_test, y_test)
    assert 0.0 <= accuracy <= 1.0
