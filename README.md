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
