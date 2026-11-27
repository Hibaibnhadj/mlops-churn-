"""
main.py
Point d'entrée du pipeline. Exemples :
    python main.py --prepare
    python main.py --train
    python main.py --evaluate
    python main.py --all
"""

import argparse

from model_pipeline import (
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
)

DATA_PATH = "Churn_Modelling.csv"
MODEL_PATH = "classifier.joblib"


def main():
    parser = argparse.ArgumentParser(description="Pipeline ML - Churn Modelling")
    parser.add_argument("--prepare", action="store_true", help="Préparer les données")
    parser.add_argument(
        "--train", action="store_true", help="Entraîner et sauvegarder le modèle"
    )
    parser.add_argument(
        "--evaluate", action="store_true", help="Évaluer le modèle sauvegardé"
    )
    parser.add_argument("--all", action="store_true", help="Exécuter tout le pipeline")
    parser.add_argument("--data", default=DATA_PATH, help="Chemin du fichier CSV")
    parser.add_argument("--model", default=MODEL_PATH, help="Chemin du modèle")
    args = parser.parse_args()

    if not (args.prepare or args.train or args.evaluate or args.all):
        parser.print_help()
        return

    if args.prepare or args.all:
        X_train, X_test, y_train, y_test = prepare_data(args.data)
        print(f"Données prêtes : train={X_train.shape}, test={X_test.shape}")

    if args.train or args.all:
        X_train, X_test, y_train, y_test = prepare_data(args.data)
        model = train_model(X_train, y_train)
        save_model(model, args.model)

    if args.evaluate or args.all:
        X_train, X_test, y_train, y_test = prepare_data(args.data)
        model = load_model(args.model)
        evaluate_model(model, X_test, y_test)


if __name__ == "__main__":
    main()
