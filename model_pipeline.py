"""
model_pipeline.py
Pipeline ML modulaire pour la prédiction du churn client (Churn_Modelling.csv).
Fonctions : prepare_data, train_model, evaluate_model, save_model, load_model.
"""

import os

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Colonnes supprimées comme dans le notebook (identifiants et variables non utilisées)
COLUMNS_TO_DROP = ["RowNumber", "CustomerId", "Surname", "Geography"]
TARGET = "Exited"
REQUIRED_COLUMNS = COLUMNS_TO_DROP + ["Gender", TARGET]


def prepare_data(csv_path="Churn_Modelling.csv", test_size=0.2, random_state=1):
    """
    Charge et prétraite les données.

    Args:
        csv_path (str): chemin du fichier CSV.
        test_size (float): proportion du jeu de test (entre 0 et 1 exclus).
        random_state (int): graine pour la reproductibilité.

    Returns:
        tuple: (X_train, X_test, y_train, y_test)

    Raises:
        FileNotFoundError: si le fichier CSV n'existe pas.
        ValueError: si test_size est invalide, si des colonnes manquent
            ou si le jeu de données est vide.
    """
    # Vérification des entrées
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"Fichier introuvable : {csv_path}")
    if not 0 < test_size < 1:
        raise ValueError("test_size doit être strictement entre 0 et 1.")

    df = pd.read_csv(csv_path)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes dans le CSV : {missing}")

    # Nettoyage
    df = df.dropna().drop_duplicates()
    if df.empty:
        raise ValueError("Le jeu de données est vide après nettoyage.")

    # Encodage de la variable Gender (Female=0, Male=1)
    df["Gender"] = LabelEncoder().fit_transform(df["Gender"])

    # Suppression des colonnes inutiles
    df = df.drop(columns=COLUMNS_TO_DROP)

    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    # Vérification des sorties
    assert len(X_train) == len(y_train) and len(X_test) == len(y_test)
    assert X_train.shape[1] == X_test.shape[1]
    return X_train, X_test, y_train, y_test


def train_model(X_train, y_train, n_estimators=100, random_state=42):
    """
    Entraîne un RandomForestClassifier.

    Args:
        X_train (DataFrame): variables explicatives d'entraînement.
        y_train (Series): cible d'entraînement.
        n_estimators (int): nombre d'arbres (> 0).
        random_state (int): graine pour la reproductibilité.

    Returns:
        RandomForestClassifier: modèle entraîné.

    Raises:
        ValueError: si les données sont vides, de tailles différentes
            ou si n_estimators est invalide.
    """
    if len(X_train) == 0 or len(y_train) == 0:
        raise ValueError("Les données d'entraînement sont vides.")
    if len(X_train) != len(y_train):
        raise ValueError("X_train et y_train n'ont pas le même nombre de lignes.")
    if n_estimators <= 0:
        raise ValueError("n_estimators doit être > 0.")

    model = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    """
    Évalue le modèle et affiche les métriques.

    Args:
        model: modèle entraîné (doit avoir une méthode predict).
        X_test (DataFrame): variables explicatives de test.
        y_test (Series): cible de test.

    Returns:
        float: accuracy sur le jeu de test (entre 0 et 1).

    Raises:
        ValueError: si le modèle n'a pas de méthode predict ou si
            les données de test sont vides ou de tailles différentes.
    """
    if not hasattr(model, "predict"):
        raise ValueError("Le modèle fourni n'a pas de méthode predict.")
    if len(X_test) == 0 or len(X_test) != len(y_test):
        raise ValueError("Données de test vides ou de tailles différentes.")

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"Accuracy : {accuracy * 100:.2f}%")
    print("\nMatrice de confusion :")
    print(confusion_matrix(y_test, y_pred))
    print("\nRapport de classification :")
    print(classification_report(y_test, y_pred))
    return accuracy


def save_model(model, path="classifier.joblib"):
    """
    Sauvegarde le modèle avec joblib.

    Raises:
        ValueError: si le modèle n'a pas de méthode predict.
    """
    if not hasattr(model, "predict"):
        raise ValueError("L'objet à sauvegarder n'est pas un modèle valide.")
    joblib.dump(model, path)
    print(f"Modèle sauvegardé dans : {path}")


def load_model(path="classifier.joblib"):
    """
    Charge un modèle sauvegardé avec joblib.

    Raises:
        FileNotFoundError: si le fichier du modèle n'existe pas
            (lancer d'abord --train).
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Modèle introuvable : {path}. Lancez d'abord : python main.py --train"
        )
    model = joblib.load(path)
    print(f"Modèle chargé depuis : {path}")
    return model


# Ordre des colonnes attendu par le modèle (après prepare_data)
FEATURES = [
    "CreditScore",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
]
GENDER_MAPPING = {"Female": 0, "Male": 1}


def predict(model, customer):
    """
    Prédit si un client va quitter la banque (churn).

    Args:
        model: modèle entraîné (doit avoir predict et predict_proba).
        customer (dict): caractéristiques du client, avec Gender = "Male"/"Female".

    Returns:
        dict: {"prediction": 0 ou 1, "label": str, "probability_churn": float}

    Raises:
        ValueError: si une caractéristique manque ou si Gender est invalide.
    """
    missing = [f for f in FEATURES if f not in customer]
    if missing:
        raise ValueError(f"Caractéristiques manquantes : {missing}")

    data = dict(customer)
    if data["Gender"] not in GENDER_MAPPING:
        raise ValueError("Gender doit être 'Male' ou 'Female'.")
    data["Gender"] = GENDER_MAPPING[data["Gender"]]

    X = pd.DataFrame([data])[FEATURES]
    prediction = int(model.predict(X)[0])
    probability = float(model.predict_proba(X)[0][1])

    return {
        "prediction": prediction,
        "label": "Le client va partir" if prediction == 1 else "Le client reste",
        "probability_churn": round(probability, 4),
    }
