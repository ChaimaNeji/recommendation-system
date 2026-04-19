"""
Étape 2 — API REST avec FastAPI pour le système de recommandation.
"""

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import os
import sys

sys.path.append(os.path.dirname(__file__))
from model import (
    CustomKNN,
    evaluate_custom_knn,
    evaluate_surprise_algo,
    predict_surprise,
    SURPRISE_AVAILABLE,
    ALGO_MAP,
)

# ─── App init ─────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Système de Recommandation",
    description=(
        "API REST pour un système de recommandation basé sur KNN. "
        "Étapes : KNN custom + Surprise + FastAPI + Docker + CI/CD."
    ),
    version="1.0.0",
)

DATA_PATH = os.environ.get(
    "DATA_PATH",
    os.path.join(os.path.dirname(__file__), "..", "data", "ratings.csv"),
)

# ─── Schémas Pydantic ─────────────────────────────────────────────────────────

class PredictRequest(BaseModel):
    user_id: str
    item_id: str
    algorithm: str = "KNNBasic"
    k: int = 5

class BenchmarkRequest(BaseModel):
    k: int = 5

# ─── Routes ───────────────────────────────────────────────────────────────────

@app.get("/", summary="Health check")
def root():
    return {
        "status": "ok",
        "message": "Système de recommandation opérationnel 🎬",
        "surprise_available": SURPRISE_AVAILABLE,
    }


@app.post("/predict", summary="Prédire la note d'un item pour un utilisateur")
def predict(req: PredictRequest):
    """
    Prédit la note qu'un utilisateur donnerait à un item.

    - **user_id** : identifiant de l'utilisateur
    - **item_id** : identifiant de l'item (film)
    - **algorithm** : KNNBasic | KNNWithMeans | KNNWithZScore | KNNBaseline | CustomKNN
    - **k** : nombre de voisins
    """
    if req.algorithm == "CustomKNN":
        import csv
        rows = []
        with open(DATA_PATH) as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append((int(row["userId"]), int(row["movieId"]), float(row["rating"])))
        model = CustomKNN(k=req.k)
        model.fit(rows)
        score = model.predict(int(req.user_id), int(req.item_id))
        return {"algorithm": "CustomKNN", "user_id": req.user_id, "item_id": req.item_id, "predicted_rating": round(score, 2)}

    if not SURPRISE_AVAILABLE:
        raise HTTPException(status_code=503, detail="Bibliothèque Surprise non installée.")

    if req.algorithm not in ALGO_MAP:
        raise HTTPException(
            status_code=400,
            detail=f"Algorithme inconnu. Choisir parmi : {list(ALGO_MAP.keys())} ou CustomKNN",
        )

    score = predict_surprise(req.algorithm, req.user_id, req.item_id, DATA_PATH, req.k)
    return {
        "algorithm": req.algorithm,
        "user_id": req.user_id,
        "item_id": req.item_id,
        "predicted_rating": score,
    }


@app.post("/benchmark", summary="Comparer tous les algorithmes disponibles")
def benchmark(req: BenchmarkRequest):
    """
    Entraîne et évalue tous les algorithmes disponibles.
    Retourne RMSE, MAE et temps d'exécution pour chacun.
    """
    results = []

    # KNN Custom
    results.append(evaluate_custom_knn(DATA_PATH, k=req.k, sim="cosine"))
    results.append(evaluate_custom_knn(DATA_PATH, k=req.k, sim="pearson"))

    # Surprise
    if SURPRISE_AVAILABLE:
        for algo_name in ALGO_MAP:
            results.append(evaluate_surprise_algo(algo_name, DATA_PATH, k=req.k))

    # Trier par RMSE croissant
    results.sort(key=lambda x: x.get("rmse", 9999))
    return {"k": req.k, "results": results}


@app.get("/algorithms", summary="Liste des algorithmes disponibles")
def list_algorithms():
    surprise_algos = list(ALGO_MAP.keys()) if SURPRISE_AVAILABLE else []
    return {
        "custom": ["CustomKNN (cosine)", "CustomKNN (pearson)"],
        "surprise": surprise_algos,
    }
