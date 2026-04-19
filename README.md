# 🎬 Système de Recommandation — KNN & Déploiement

Projet académique de recommandation collaborative passant par 4 étapes :  
**KNN custom → Surprise → FastAPI → Docker → GitHub Actions**

---

## 📁 Structure du projet

```
recommendation-system/
├── app/
│   ├── main.py          # API FastAPI (Étape 2)
│   └── model.py         # KNN custom + wrappers Surprise (Étape 1)
├── data/
│   ├── generate_data.py # Génération du dataset
│   └── ratings.csv      # Dataset (userId, movieId, rating)
├── tests/
│   └── test_model.py    # Tests unitaires & intégration
├── .github/
│   └── workflows/
│       └── ci.yml       # GitHub Actions CI/CD (Étape 4)
├── Dockerfile           # Image Docker (Étape 3)
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## 🚀 Installation locale

```bash
# 1. Cloner le dépôt
git clone https://github.com/<votre-org>/recommendation-system.git
cd recommendation-system

# 2. Créer un environnement virtuel
python -m venv venv
source venv/bin/activate       # Linux/Mac
# venv\Scripts\activate        # Windows

# 3. Installer les dépendances
pip install -r requirements.txt

# 4. Générer le dataset
python data/generate_data.py

# 5. Lancer l'API
uvicorn app.main:app --reload
```

L'API est disponible sur : http://localhost:8000  
Documentation Swagger : http://localhost:8000/docs

---

## 📊 Étape 1 — Benchmark des algorithmes

```python
from app.model import evaluate_custom_knn, evaluate_surprise_algo

# KNN custom
print(evaluate_custom_knn("data/ratings.csv", k=5))

# KNN Surprise
for algo in ["KNNBasic", "KNNWithMeans", "KNNWithZScore", "KNNBaseline"]:
    print(evaluate_surprise_algo(algo, "data/ratings.csv", k=5))
```

---

## 🔌 Étape 2 — API FastAPI

### Endpoints disponibles

| Méthode | Route          | Description                        |
|---------|----------------|------------------------------------|
| GET     | `/`            | Health check                       |
| GET     | `/algorithms`  | Liste des algorithmes              |
| POST    | `/predict`     | Prédire la note user/item          |
| POST    | `/benchmark`   | Comparer tous les algorithmes      |

### Exemple de prédiction

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"user_id": "1", "item_id": "42", "algorithm": "KNNWithMeans", "k": 5}'
```

```json
{
  "algorithm": "KNNWithMeans",
  "user_id": "1",
  "item_id": "42",
  "predicted_rating": 3.74
}
```

### Exemple de benchmark

```bash
curl -X POST http://localhost:8000/benchmark \
  -H "Content-Type: application/json" \
  -d '{"k": 5}'
```

---

## 🐳 Étape 3 — Docker

```bash
# Build de l'image
docker build -t recommendation-system .

# Lancer le conteneur
docker run -p 8000:8000 recommendation-system

# Ou avec Docker Compose
docker-compose up --build
```

Tester l'API dans Docker :
```bash
curl http://localhost:8000/
curl http://localhost:8000/algorithms
```

---

## ⚙️ Étape 4 — GitHub Actions

Le workflow `.github/workflows/ci.yml` s'exécute à chaque `push` sur `main` ou `develop` :

1. **Tests** : Exécution de `pytest` sur tous les tests unitaires
2. **Docker Build** : Construction de l'image + test des endpoints
3. **Docker Push** *(sur main uniquement)* : Publication sur Docker Hub

### Secrets à configurer sur GitHub
```
DOCKERHUB_USERNAME  → votre username Docker Hub
DOCKERHUB_TOKEN     → votre access token Docker Hub
```

---

## 🧪 Tests

```bash
pytest tests/ -v
```

---

## 📈 Pistes d'amélioration (bonus 10 pts)

| Amélioration | Description |
|---|---|
| **Dataset réel** | Utiliser MovieLens 100K ou 1M |
| **SVD / NMF** | Comparer avec la factorisation matricielle |
| **Grid Search** | Optimiser `k` et la similarité automatiquement |
| **Métriques enrichies** | Précision, Rappel, nDCG, couverture |
| **Top-N Recommandations** | Endpoint `/recommend/{user_id}` |
| **Interface web** | Dashboard Streamlit ou React |

---

## 📋 Kanban GitHub

Le suivi des tâches est géré via le **tableau Kanban GitHub Projects** :

- `🔲 Todo` → `🔄 In Progress` → `✅ Done`
- Une carte par étape + une carte par amélioration bonus

---

## 👥 Équipe

| Membre | Rôles |
|--------|-------|
| ...    | ...   |
