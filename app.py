"""API pédagogique pour estimer le prix d'une annonce Airbnb à Amsterdam.

Le modèle et le schéma des colonnes sont exportés depuis le notebook.
L'API reproduit les variables construites et l'encodage get_dummies du projet.
"""

from __future__ import annotations

import math
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "artifacts" / "airbnb_model.joblib"

# Variables numériques du modèle, après création des variables dérivées.
COLONNES_NUM = [
    "accommodates", "bedrooms", "beds", "minimum_nights", "maximum_nights",
    "availability_30", "availability_365", "number_of_reviews",
    "number_of_reviews_ltm", "number_of_reviews_l30d", "estimated_occupancy_l365d",
    "reviews_per_month", "review_scores_rating", "review_scores_accuracy",
    "review_scores_cleanliness", "review_scores_checkin",
    "review_scores_communication", "review_scores_location", "review_scores_value",
    "host_listings_count", "calculated_host_listings_count",
    "calculated_host_listings_count_entire_homes",
    "calculated_host_listings_count_private_rooms",
    "calculated_host_listings_count_shared_rooms", "latitude", "longitude",
    "host_is_superhost", "host_identity_verified", "host_has_profile_pic",
    "has_availability", "bathrooms_num", "bath_shared", "n_amenities",
    "has_dishwasher", "has_ac", "has_elevator", "has_bathtub", "desc_len",
    "has_reviews", "dist_centre_km",
]
COLONNES_CAT = ["room_type", "neighbourhood_cleansed", "property_type"]


class ListingInput(BaseModel):
    """Caractéristiques d'une annonce; les autres variables sont imputées par le modèle."""

    model_config = ConfigDict(extra="forbid")

    accommodates: float = Field(gt=0, description="Capacité d'accueil, personnes")
    room_type: str = Field(min_length=1, description="Type de chambre/logement")
    neighbourhood_cleansed: str = Field(min_length=1, description="Quartier nettoyé")
    property_type: str = Field(min_length=1, description="Type de propriété")

    bedrooms: float | None = Field(default=None, ge=0)
    beds: float | None = Field(default=None, ge=0)
    minimum_nights: float | None = Field(default=None, ge=0)
    maximum_nights: float | None = Field(default=None, ge=0)
    availability_30: float | None = Field(default=None, ge=0, le=30)
    availability_365: float | None = Field(default=None, ge=0, le=365)
    number_of_reviews: float | None = Field(default=None, ge=0)
    number_of_reviews_ltm: float | None = Field(default=None, ge=0)
    number_of_reviews_l30d: float | None = Field(default=None, ge=0)
    estimated_occupancy_l365d: float | None = Field(default=None, ge=0)
    reviews_per_month: float | None = Field(default=None, ge=0)
    review_scores_rating: float | None = Field(default=None, ge=0, le=5)
    review_scores_accuracy: float | None = Field(default=None, ge=0, le=5)
    review_scores_cleanliness: float | None = Field(default=None, ge=0, le=5)
    review_scores_checkin: float | None = Field(default=None, ge=0, le=5)
    review_scores_communication: float | None = Field(default=None, ge=0, le=5)
    review_scores_location: float | None = Field(default=None, ge=0, le=5)
    review_scores_value: float | None = Field(default=None, ge=0, le=5)
    host_listings_count: float | None = Field(default=None, ge=0)
    calculated_host_listings_count: float | None = Field(default=None, ge=0)
    calculated_host_listings_count_entire_homes: float | None = Field(default=None, ge=0)
    calculated_host_listings_count_private_rooms: float | None = Field(default=None, ge=0)
    calculated_host_listings_count_shared_rooms: float | None = Field(default=None, ge=0)
    latitude: float | None = Field(default=None, ge=52.0, le=53.0)
    longitude: float | None = Field(default=None, ge=4.0, le=5.0)

    host_is_superhost: bool | str | None = None
    host_identity_verified: bool | str | None = None
    host_has_profile_pic: bool | str | None = None
    has_availability: bool | str | None = None

    bathrooms_text: str | None = None
    amenities: list[str] | str | None = None
    description: str | None = None


class PredictionResponse(BaseModel):
    estimated_price_eur: float
    interval_low_eur: float
    interval_high_eur: float
    currency: str = "EUR"
    model: str
    warnings: list[str]
    note: str


app = FastAPI(
    title="Airbnb Amsterdam — estimation de prix",
    description=(
        "Prototype pédagogique de prédiction du prix par nuit. "
        "Les résultats sont indicatifs et ne garantissent ni réservation ni revenu."
    ),
    version="1.0.0",
)


@lru_cache(maxsize=1)
def load_bundle() -> dict[str, Any]:
    """Charger une seule fois l'artefact exporté par le notebook."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Artefact absent : {MODEL_PATH}. Exécutez d'abord la cellule d'export du notebook."
        )

    bundle = joblib.load(MODEL_PATH)
    saved_version = bundle.get("sklearn_version")
    if saved_version and saved_version != sklearn.__version__:
        raise RuntimeError(
            "Version scikit-learn différente de celle de l'entraînement "
            f"(artefact={saved_version}, API={sklearn.__version__}). "
            "Utilisez la même version que dans l'environnement du notebook."
        )
    return bundle


def _to_binary(value: bool | str | None) -> float | None:
    """Convertir les valeurs t/f du CSV ou un booléen en 1/0."""
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    normalized = str(value).strip().lower()
    if normalized in {"t", "true", "1", "yes", "oui"}:
        return 1
    if normalized in {"f", "false", "0", "no", "non"}:
        return 0
    return None


def _numeric_features(listing: ListingInput) -> dict[str, float | None]:
    """Recréer les variables construites comme dans le notebook."""
    values: dict[str, float | None] = {
        column: getattr(listing, column, None)
        for column in COLONNES_NUM
        if column not in {
            "host_is_superhost", "host_identity_verified", "host_has_profile_pic",
            "has_availability", "bathrooms_num", "bath_shared", "n_amenities",
            "has_dishwasher", "has_ac", "has_elevator", "has_bathtub",
            "desc_len", "has_reviews", "dist_centre_km",
        }
    }

    # Le CSV encode les booléens sous la forme t/f.
    for column in [
        "host_is_superhost", "host_identity_verified", "host_has_profile_pic",
        "has_availability",
    ]:
        values[column] = _to_binary(getattr(listing, column))

    # bathrooms_num : premier nombre de bathrooms_text; bath_shared : présence de "shared".
    bathrooms_text = listing.bathrooms_text or ""
    match = re.match(r"\s*(\d+(?:\.\d+)?)", bathrooms_text)
    values["bathrooms_num"] = float(match.group(1)) if match else None
    values["bath_shared"] = int("shared" in bathrooms_text.lower())

    # Reproduire les quatre indicateurs et le nombre d'équipements.
    if listing.amenities is None:
        amenities_text = ""
        values["n_amenities"] = None
        values["has_dishwasher"] = None
        values["has_ac"] = None
        values["has_elevator"] = None
        values["has_bathtub"] = None
    else:
        if isinstance(listing.amenities, list):
            amenities_text = ", ".join(listing.amenities)
            values["n_amenities"] = len(listing.amenities) if listing.amenities else None
        else:
            amenities_text = listing.amenities
            values["n_amenities"] = amenities_text.count(",") + 1 if amenities_text else None
        text_lower = amenities_text.lower()
        values["has_dishwasher"] = int("dishwasher" in text_lower)
        values["has_ac"] = int("air conditioning" in text_lower)
        values["has_elevator"] = int("elevator" in text_lower)
        values["has_bathtub"] = int("bathtub" in text_lower)

    values["desc_len"] = len(listing.description) if listing.description is not None else None
    review_count = listing.number_of_reviews
    values["has_reviews"] = int(review_count > 0) if review_count is not None else None

    # Même distance euclidienne approximative à la place du Dam que dans le notebook.
    if listing.latitude is not None and listing.longitude is not None:
        dy = (listing.latitude - 52.3731) * 111
        dx = (listing.longitude - 4.8932) * 111 * math.cos(math.radians(52.3731))
        values["dist_centre_km"] = math.sqrt(dx**2 + dy**2)
    else:
        values["dist_centre_km"] = None

    return values


def _prepare_features(listing: ListingInput, bundle: dict[str, Any]) -> tuple[pd.DataFrame, list[str]]:
    """Appliquer get_dummies et réaligner sur les colonnes d'entraînement."""
    row: dict[str, Any] = _numeric_features(listing)
    row.update({
        "room_type": listing.room_type,
        "neighbourhood_cleansed": listing.neighbourhood_cleansed,
        "property_type": listing.property_type,
    })

    categories = bundle.get("category_values", {})
    warnings: list[str] = []
    for column in ["room_type", "neighbourhood_cleansed"]:
        allowed = categories.get(column, [])
        if allowed and row[column] not in allowed:
            warnings.append(
                f"Modalité {column} inconnue du jeu d'entraînement : {row[column]!r}."
            )

    property_type = listing.property_type
    known_properties = categories.get("property_type", [])
    top_properties = bundle.get("property_type_top8", [])
    if known_properties and property_type not in known_properties and property_type != "Other":
        warnings.append(
            f"Type de propriété inconnu du jeu d'entraînement : {property_type!r}; regroupé sous 'Other'."
        )
    if top_properties and property_type not in top_properties:
        row["property_type"] = "Other"

    raw = pd.DataFrame([row], columns=COLONNES_NUM + COLONNES_CAT)
    encoded = pd.get_dummies(raw, columns=COLONNES_CAT, dtype=int)
    feature_columns = bundle["feature_columns"]
    encoded = encoded.reindex(columns=feature_columns, fill_value=0)

    missing = [column for column in COLONNES_NUM if row.get(column) is None]
    if missing:
        warnings.append(
            f"{len(missing)} caractéristiques numériques absentes seront imputées par les médianes du train."
        )
    return encoded, warnings


@app.get("/")
def home() -> dict[str, str]:
    return {
        "message": "API de démonstration Airbnb Amsterdam. Ouvrir /docs pour tester /predict.",
        "documentation": "/docs",
    }


@app.get("/health")
def health() -> dict[str, str | bool]:
    return {"status": "ok", "model_file_available": MODEL_PATH.exists()}


@app.get("/metadata")
def metadata() -> dict[str, Any]:
    """Lister les modalités observées pour aider à remplir la requête."""
    try:
        bundle = load_bundle()
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    return {
        "category_values": bundle.get("category_values", {}),
        "property_type_top8": bundle.get("property_type_top8", []),
        "required_fields": [
            "accommodates", "room_type", "neighbourhood_cleansed", "property_type"
        ],
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(listing: ListingInput) -> PredictionResponse:
    """Retourner un prix central et une fourchette empirique indicative."""
    try:
        bundle = load_bundle()
        features, warnings = _prepare_features(listing, bundle)
        predicted_log_price = float(bundle["model"].predict(features)[0])
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Erreur pendant la prédiction : {error}") from error

    estimated_price = math.exp(predicted_log_price)
    factor = float(bundle.get("factor", 1.0))
    return PredictionResponse(
        estimated_price_eur=round(estimated_price, 2),
        interval_low_eur=round(estimated_price / factor, 2),
        interval_high_eur=round(estimated_price * factor, 2),
        model=bundle.get("model_name", "Gradient Boosting — version notebook"),
        warnings=warnings,
        note=(
            "Estimation indicative pour une annonce Airbnb à Amsterdam. "
            "La fourchette est empirique sur le split du projet; elle ne garantit pas le prix de réservation."
        ),
    )
