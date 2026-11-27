"""
deploiement_prefect.py
Planifie les flows Prefect (une fois par jour).

Lancement (serveur Prefect démarré dans un autre terminal) :
    python deploiement_prefect.py
"""

from prefect import serve

from pipeline_prefect import all_flow, evaluate_flow, train_flow

if __name__ == "__main__":
    all_deployment = all_flow.to_deployment(
        name="ml-pipeline-all",
        cron="0 8 * * *",  # tous les jours à 08h00
    )
    train_deployment = train_flow.to_deployment(
        name="ml-pipeline-train",
        interval=86400,  # une fois par jour (en secondes)
    )
    evaluate_deployment = evaluate_flow.to_deployment(name="ml-pipeline-evaluate")

    serve(all_deployment, train_deployment, evaluate_deployment)
