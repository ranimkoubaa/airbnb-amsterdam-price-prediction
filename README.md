# Prédiction du prix Airbnb à Amsterdam — Data Mining, Machine Learning & Déploiement

Projet de Data Mining & Machine Learning (2ème année Cycle Ingénieur Informatique — IIT, 2026–2027) visant à **estimer le prix par nuit (en EUR)** d’une annonce Airbnb à Amsterdam afin d’aider un hôte à fixer un tarif cohérent avec le marché, accompagné d’une fourchette empirique indicative et d’une API déployable avec **FastAPI** et **Docker**.

---

## 1. Jeu de données et problématique

- **Source :** Inside Airbnb — Amsterdam (`listings.csv`, scrape du 17/09/2026, licence CC0 1.0).
- **Volume :** 10 612 annonces brutes × 90 colonnes ; **6 032 annonces exploitables** après filtrage (annonces avec prix et prix ≤ 3 000 €), **44 variables** avant encodage (**75 colonnes** après `get_dummies`).
- **Tâche :** Régression supervisée sur le **logarithme du prix** (`log(price)`) afin de traiter la forte asymétrie de la cible et mesurer les écarts de façon multiplicative.

---

## 2. Contenu du dépôt

```text
.
├── Projet_DM_ML_Airbnb_Amsterdam_final_avec_NLP_et_deploiement.ipynb  # Notebook complet (EDA → NLP → Déploiement)
├── airbnb_amsterdam_price_prediction.ipynb                            # Version initiale EDA
├── listings.csv                                                       # Jeu de données Inside Airbnb Amsterdam
├── app.py                                                             # API FastAPI (/health, /metadata, /predict)
├── artifacts/
│   ├── airbnb_model.joblib                                            # Modèle Gradient Boosting + métadonnées exportées
│   └── requirements-model.txt                                         # Verrou exact de scikit-learn (1.9.1)
├── tests/
│   └── test_api.py                                                    # Tests automatisés de l’API (pytest)
├── exemple_requete.json                                               # Exemple de payload JSON pour /predict
├── requirements.txt                                                   # Dépendances de l’API
├── requirements-dev.txt                                               # Dépendances de test (pytest, httpx)
├── Dockerfile                                                         # Image Docker Python 3.12-slim
└── .dockerignore / .gitignore
```

---

## 3. Méthodologie du projet (Notebook)

Le notebook `Projet_DM_ML_Airbnb_Amsterdam_final_avec_NLP_et_deploiement.ipynb` est reproductible de haut en bas (`RANDOM_STATE = 42`) et suit les étapes suivantes :

1. **Contexte, dataset et problématique** : vérification de la devise (`EUR`), définition du périmètre et dictionnaire des variables.
2. **Exploration des données (6 analyses EDA)** :
   - EDA 1 — Valeurs manquantes
   - EDA 2 — Distribution du prix
   - EDA 3 — Doublons, incohérences, fuites et redondances
   - EDA 4 — Comparaison par groupes (quartier, type de logement, etc.)
   - EDA 5 — Corrélations avec le prix
   - EDA 6 — Valeurs aberrantes et dimension géographique
3. **Préparation et prétraitement (6 techniques)** :
   - Nettoyage des colonnes inutiles/fuites et des prix extrêmes (> 3 000 €)
   - Construction de variables dérivées (`bathrooms_num`, `bath_shared`, `n_amenities`, `has_dishwasher`, `has_ac`, `has_elevator`, `has_bathtub`, `desc_len`, `has_reviews`, `dist_centre_km` par rapport à la place du Dam)
   - Encodage catégoriel (`get_dummies` sur `room_type`, `neighbourhood_cleansed`, `property_type` avec regroupement `Other`)
   - Transformation logarithmique de la cible (`log(prix)`)
   - Suppression des variables redondantes
   - Imputation des valeurs manquantes par la médiane (`SimpleImputer`) et comparaison de mises à l’échelle
4. **Apprentissage supervisé (6 algorithmes tabulaires)** :
   - Ridge, KNN, Arbre de décision, Random Forest (Bagging), Gradient Boosting (Boosting) et LightGBM, optimisés par validation croisée (`GridSearchCV`).
5. **Évaluation et comparaison** : comparaison sur validation croisée commune puis évaluation sur le jeu de test séparé.
6. **Extension NLP** : vectorisation **TF-IDF** sur le titre et la description avec régression **Ridge** sur le même découpage train/test pour mesurer l’apport du texte seul.
7. **Étude comparative de la littérature** : mise en perspective avec des travaux publiés sur la prédiction de prix Airbnb (dont Amsterdam).
8. **Scénario de déploiement & export** : export de `artifacts/airbnb_model.joblib` et `artifacts/requirements-model.txt` pour servir le modèle via FastAPI et Docker.

---

## 4. Reproduire le notebook et exporter le modèle

1. Installer les dépendances du notebook : `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`, `lightgbm`.
2. Placer `listings.csv` dans le dossier du projet et exécuter `Projet_DM_ML_Airbnb_Amsterdam_final_avec_NLP_et_deploiement.ipynb` de haut en bas.
3. La dernière cellule génère `artifacts/airbnb_model.joblib` et `artifacts/requirements-model.txt`.

> L’artefact contient un objet sérialisé avec `joblib`. Ne charger que le fichier produit par votre propre notebook : un fichier joblib provenant d’une source non fiable peut exécuter du code au chargement.

---

## 5. Lancer l’API localement (FastAPI)

Depuis ce dossier, avec **Python 3.12** :

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell : .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -r artifacts/requirements-model.txt
uvicorn app:app --reload
```

- Documentation interactive Swagger : `http://127.0.0.1:8000/docs`
- État du service : `GET http://127.0.0.1:8000/health`
- Catégories connues du modèle : `GET http://127.0.0.1:8000/metadata`
- Prédiction : `POST http://127.0.0.1:8000/predict` avec par exemple :

```json
{
  "accommodates": 2,
  "room_type": "Private room",
  "neighbourhood_cleansed": "Centrum-West",
  "property_type": "Private room",
  "bedrooms": 1,
  "beds": 1,
  "latitude": 52.3731,
  "longitude": 4.8932,
  "bathrooms_text": "1 shared bath",
  "amenities": ["Wifi", "Air conditioning", "Dishwasher"],
  "description": "Bright private room near the canal",
  "number_of_reviews": 12,
  "host_is_superhost": true,
  "has_availability": true
}
```

Les champs requis sont `accommodates`, `room_type`, `neighbourhood_cleansed` et `property_type` ; les variables manquantes sont imputées par le `SimpleImputer` ajusté pendant l’entraînement et signalées dans `warnings`.

### Lancer les tests

```bash
python -m pip install -r requirements-dev.txt
python -m pip install -r artifacts/requirements-model.txt
python -m pytest -q
```

---

## 6. Construire et lancer avec Docker

Docker Desktop / Docker Engine doit être démarré :

```bash
docker build -t airbnb-amsterdam-api .
docker run --rm -p 8000:8000 airbnb-amsterdam-api
```

Ouvrir ensuite `http://127.0.0.1:8000/docs` (`Ctrl+C` pour arrêter le conteneur).

---

## 7. Notes techniques et limites

- L’API inverse la transformation `log(prix)` avec `exp()` avant de retourner le prix en euros.
- L’API vérifie que la version de `scikit-learn` correspond exactement à celle de l’entraînement (`artifacts/requirements-model.txt`).
- Le notebook réalise l’encodage catégoriel avant le découpage ; ce prototype conserve ce choix pédagogique (pour une mise en production, il faudrait encapsuler l’encodage dans un `ColumnTransformer` ajusté uniquement sur le train).
- La fourchette est empirique sur le découpage du projet et ne constitue ni une garantie statistique ni une garantie de revenu.
