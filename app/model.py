"""
Étape 1 — Comparaison KNN personnalisé vs bibliothèque Surprise.
"""

import time
import math
import csv
from collections import defaultdict
from typing import Optional
import os

# ─── Custom KNN (implémentation manuelle) ────────────────────────────────────

class CustomKNN:
    """KNN collaboratif user-based implémenté from scratch."""

    def __init__(self, k: int = 5, sim_metric: str = "cosine"):
        self.k = k
        self.sim_metric = sim_metric
        self.ratings: dict[int, dict[int, float]] = defaultdict(dict)

    def fit(self, data: list[tuple[int, int, float]]):
        self.ratings = defaultdict(dict)
        for user, item, rating in data:
            self.ratings[user][item] = rating
        return self

    def _cosine_similarity(self, u: int, v: int) -> float:
        items_u = set(self.ratings[u].keys())
        items_v = set(self.ratings[v].keys())
        common = items_u & items_v
        if not common:
            return 0.0
        dot = sum(self.ratings[u][i] * self.ratings[v][i] for i in common)
        norm_u = math.sqrt(sum(self.ratings[u][i] ** 2 for i in items_u))
        norm_v = math.sqrt(sum(self.ratings[v][i] ** 2 for i in items_v))
        if norm_u == 0 or norm_v == 0:
            return 0.0
        return dot / (norm_u * norm_v)

    def _pearson_similarity(self, u: int, v: int) -> float:
        common = set(self.ratings[u]) & set(self.ratings[v])
        n = len(common)
        if n == 0:
            return 0.0
        mean_u = sum(self.ratings[u][i] for i in common) / n
        mean_v = sum(self.ratings[v][i] for i in common) / n
        num = sum((self.ratings[u][i] - mean_u) * (self.ratings[v][i] - mean_v) for i in common)
        den = math.sqrt(
            sum((self.ratings[u][i] - mean_u) ** 2 for i in common) *
            sum((self.ratings[v][i] - mean_v) ** 2 for i in common)
        )
        return num / den if den != 0 else 0.0

    def _similarity(self, u: int, v: int) -> float:
        if self.sim_metric == "pearson":
            return self._pearson_similarity(u, v)
        return self._cosine_similarity(u, v)

    def predict(self, user_id: int, item_id: int) -> float:
        if user_id not in self.ratings:
            return 3.0  # default prediction

        sims = []
        for other_user in self.ratings:
            if other_user == user_id:
                continue
            if item_id in self.ratings[other_user]:
                sim = self._similarity(user_id, other_user)
                sims.append((sim, self.ratings[other_user][item_id]))

        sims.sort(key=lambda x: x[0], reverse=True)
        neighbors = sims[:self.k]

        if not neighbors:
            return 3.0

        num = sum(s * r for s, r in neighbors)
        den = sum(abs(s) for s, _ in neighbors)
        pred = num / den if den != 0 else 3.0
        return max(0.5, min(5.0, pred))


# ─── Surprise KNN Wrapper ────────────────────────────────────────────────────

try:
    from surprise import Dataset, Reader, accuracy
    from surprise.model_selection import train_test_split
    from surprise import KNNBasic, KNNWithMeans, KNNWithZScore, KNNBaseline
    SURPRISE_AVAILABLE = True
except ImportError:
    SURPRISE_AVAILABLE = False


ALGO_MAP = {
    "KNNBasic":    lambda k: KNNBasic(k=k, verbose=False),
    "KNNWithMeans": lambda k: KNNWithMeans(k=k, verbose=False),
    "KNNWithZScore": lambda k: KNNWithZScore(k=k, verbose=False),
    "KNNBaseline":  lambda k: KNNBaseline(k=k, verbose=False),
}


def load_surprise_data(csv_path: str):
    reader = Reader(line_format="user item rating", sep=",", rating_scale=(0.5, 5), skip_lines=1)
    data = Dataset.load_from_file(csv_path, reader=reader)
    return data


def evaluate_surprise_algo(algo_name: str, csv_path: str, k: int = 5):
    """Entraîne et évalue un algo Surprise. Retourne RMSE, MAE, temps."""
    if not SURPRISE_AVAILABLE:
        return {"error": "Surprise non installé"}

    data = load_surprise_data(csv_path)
    trainset, testset = train_test_split(data, test_size=0.2, random_state=42)

    algo = ALGO_MAP[algo_name](k)

    t0 = time.time()
    algo.fit(trainset)
    train_time = time.time() - t0

    t1 = time.time()
    predictions = algo.test(testset)
    test_time = time.time() - t1

    rmse = accuracy.rmse(predictions, verbose=False)
    mae  = accuracy.mae(predictions, verbose=False)

    return {
        "algorithm": algo_name,
        "k": k,
        "rmse": round(rmse, 4),
        "mae":  round(mae, 4),
        "train_time_s": round(train_time, 4),
        "test_time_s":  round(test_time, 4),
    }


def predict_surprise(algo_name: str, user_id: str, item_id: str, csv_path: str, k: int = 5) -> float:
    data = load_surprise_data(csv_path)
    trainset = data.build_full_trainset()
    algo = ALGO_MAP[algo_name](k)
    algo.fit(trainset)
    pred = algo.predict(user_id, item_id)
    return round(pred.est, 2)


# ─── Benchmark custom KNN ─────────────────────────────────────────────────────

def evaluate_custom_knn(csv_path: str, k: int = 5, sim: str = "cosine") -> dict:
    """Évalue le KNN custom (80/20 split manuel)."""
    rows = []
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append((int(row["userId"]), int(row["movieId"]), float(row["rating"])))

    split = int(len(rows) * 0.8)
    train_data = rows[:split]
    test_data  = rows[split:]

    model = CustomKNN(k=k, sim_metric=sim)

    t0 = time.time()
    model.fit(train_data)
    train_time = time.time() - t0

    t1 = time.time()
    errors = []
    for user, item, true_r in test_data:
        pred = model.predict(user, item)
        errors.append((pred - true_r) ** 2)
    test_time = time.time() - t1

    rmse = math.sqrt(sum(errors) / len(errors)) if errors else 0.0
    mae  = math.sqrt(sum(abs(math.sqrt(e)) for e in errors) / len(errors)) if errors else 0.0

    return {
        "algorithm": f"CustomKNN ({sim})",
        "k": k,
        "rmse": round(rmse, 4),
        "mae":  round(mae, 4),
        "train_time_s": round(train_time, 4),
        "test_time_s":  round(test_time, 4),
    }
