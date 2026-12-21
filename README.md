# Déploiement Airbnb Amsterdam — FastAPI + Docker

Prototype pédagogique pour servir le Gradient Boosting entraîné dans le notebook. L’API accepte des caractéristiques d’annonce et renvoie un prix en EUR/nuit avec la fourchette empirique calculée dans le notebook.

## 1. Exporter le modèle depuis le notebook

1. Ouvrir `Projet_DM_ML_Airbnb_Amsterdam_final_avec_NLP_et_deploiement.ipynb` dans Jupyter.
2. Placer `listings.csv` à l’endroit attendu par le notebook et exécuter ses cellules de haut en bas.
3. La dernière cellule de déploiement écrit `artifacts/airbnb_model.joblib` et `artifacts/requirements-model.txt` dans ce dossier. Elle exporte le Gradient Boosting, les colonnes exactes après encodage, les catégories connues, la version de scikit-learn et le facteur de la fourchette.
4. Si le notebook est lancé depuis un autre répertoire, copier les deux fichiers créés dans le sous-dossier `artifacts/` de ce projet.

L’artefact contient un objet sérialisé avec `joblib`. Ne charger que le fichier produit par votre propre notebook : un fichier joblib provenant d’une source non fiable peut exécuter du code au chargement.

## 2. Lancer l’API localement

Depuis ce dossier, avec Python 3.12 :

```bash
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\\Scripts\\activate
python -m pip install -r requirements.txt
python -m pip install -r artifacts/requirements-model.txt
uvicorn app:app --reload
```

Ouvrir ensuite `http://127.0.0.1:8000/docs`, choisir `POST /predict`, puis essayer le JSON ci-dessous. `/metadata` affiche les catégories observées dans les données d’entraînement.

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

Les champs principaux requis sont `accommodates`, `room_type`, `neighbourhood_cleansed` et `property_type`. Les autres variables sont facultatives : les valeurs absentes sont imputées par le `SimpleImputer` ajusté pendant l’entraînement. Plus on renseigne de caractéristiques disponibles au moment de la prédiction, plus l’entrée ressemble au protocole du notebook. L’API renvoie un avertissement lorsqu’il manque des variables ou lorsqu’une catégorie n’a pas été observée.

Pour lancer les tests simples de l’API :

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

## 3. Construire et lancer Docker
Docker doit être installé et démarré sur votre ordinateur. Exécutez l’export du notebook avant la construction : l’image inclut l’artefact modèle et le fichier qui verrouille la version exacte de scikit-learn.

```bash
docker build -t airbnb-amsterdam-api .
docker run --rm -p 8000:8000 airbnb-amsterdam-api
```

Puis ouvrir `http://127.0.0.1:8000/docs`. Pour fermer le service, arrêter le conteneur dans le terminal (`Ctrl+C`).

## Architecture

```text
Notebook entraîné
  └─ modèle + colonnes + catégories + version + facteur → artifacts/airbnb_model.joblib
                                                        │
Entrée JSON → FastAPI → variables dérivées → get_dummies + alignement des colonnes
                                                        │
                                                        └→ Gradient Boosting → prix et intervalle
                                                                  ↑
                                                        Docker image / conteneur
```

## Notes techniques et limites

- Le service inverse la transformation `log(prix)` avec `exp()` avant de retourner le prix en euros.
- La transformation des variables et `get_dummies` reproduisent le notebook pour cette démonstration; le modèle ne reçoit pas les données de test.
- L’API vérifie que la version de `scikit-learn` correspond exactement à celle de l’entraînement. Le notebook écrit cette version dans `artifacts/requirements-model.txt`, utilisé pour installer les dépendances de Docker et de l’API.
- Le notebook crée l’encodage catégoriel avant le découpage. Ce prototype conserve cette limite pédagogique; avant une mise en production, intégrer l’encodage dans un `ColumnTransformer` ajusté uniquement sur le train et refaire la validation.
- La fourchette est empirique et mesurée sur un seul découpage. Elle n’est pas une garantie statistique et l’estimation ne garantit ni réservation ni revenu.
- Cette démonstration est un service local conteneurisé, pas un déploiement public 24/7 ni un pipeline MLOps complet (CI/CD, suivi de dérive, Kubernetes, etc.).
