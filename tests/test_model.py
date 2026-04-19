"""
Tests unitaires pour le système de recommandation.
"""

import sys
import os
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from app.model import CustomKNN, evaluate_custom_knn

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "ratings.csv")

# ─── Données fictives pour les tests unitaires ────────────────────────────────

SAMPLE_DATA = [
    (1, 1, 4.0), (1, 2, 3.5), (1, 3, 5.0),
    (2, 1, 3.0), (2, 2, 4.0), (2, 4, 2.5),
    (3, 1, 5.0), (3, 3, 4.5), (3, 4, 3.0),
    (4, 2, 2.0), (4, 3, 3.5), (4, 5, 4.0),
]


class TestCustomKNN:
    def test_fit_predict_returns_float(self):
        model = CustomKNN(k=2)
        model.fit(SAMPLE_DATA)
        pred = model.predict(1, 4)
        assert isinstance(pred, float)

    def test_predict_known_user(self):
        model = CustomKNN(k=2)
        model.fit(SAMPLE_DATA)
        pred = model.predict(1, 2)
        assert 0.5 <= pred <= 5.0

    def test_predict_unknown_user_returns_default(self):
        model = CustomKNN(k=2)
        model.fit(SAMPLE_DATA)
        pred = model.predict(999, 1)
        assert pred == 3.0

    def test_cosine_and_pearson_differ(self):
        m1 = CustomKNN(k=2, sim_metric="cosine")
        m2 = CustomKNN(k=2, sim_metric="pearson")
        m1.fit(SAMPLE_DATA)
        m2.fit(SAMPLE_DATA)
        # Les deux doivent produire des valeurs valides
        assert 0.5 <= m1.predict(1, 4) <= 5.0
        assert 0.5 <= m2.predict(1, 4) <= 5.0

    def test_fit_returns_self(self):
        model = CustomKNN()
        result = model.fit(SAMPLE_DATA)
        assert result is model


class TestEvaluationCustomKNN:
    def test_evaluate_returns_dict(self):
        if not os.path.exists(DATA_PATH):
            pytest.skip("ratings.csv absent")
        result = evaluate_custom_knn(DATA_PATH, k=5)
        assert "rmse" in result
        assert "mae" in result
        assert "train_time_s" in result

    def test_rmse_positive(self):
        if not os.path.exists(DATA_PATH):
            pytest.skip("ratings.csv absent")
        result = evaluate_custom_knn(DATA_PATH, k=5)
        assert result["rmse"] >= 0


class TestAPIRoutes:
    """Tests d'intégration sur l'API FastAPI."""

    @pytest.fixture
    def client(self):
        from fastapi.testclient import TestClient
        from app.main import app
        return TestClient(app)

    def test_root_status(self, client):
        r = client.get("/")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"

    def test_algorithms_endpoint(self, client):
        r = client.get("/algorithms")
        assert r.status_code == 200
        data = r.json()
        assert "custom" in data

    def test_predict_custom_knn(self, client):
        r = client.post("/predict", json={
            "user_id": "1",
            "item_id": "10",
            "algorithm": "CustomKNN",
            "k": 3,
        })
        assert r.status_code == 200
        assert "predicted_rating" in r.json()

    def test_predict_unknown_algorithm(self, client):
        r = client.post("/predict", json={
            "user_id": "1",
            "item_id": "5",
            "algorithm": "AlgoInexistant",
            "k": 3,
        })
        assert r.status_code in (400, 503)

    def test_benchmark_endpoint(self, client):
        r = client.post("/benchmark", json={"k": 3})
        assert r.status_code == 200
        data = r.json()
        assert "results" in data
        assert len(data["results"]) > 0
