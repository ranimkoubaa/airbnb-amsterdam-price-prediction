import math

import numpy as np
from fastapi.testclient import TestClient

import app as service


class FauxModele:
    def predict(self, features):
        assert "bath_shared" in features.columns
        assert "has_dishwasher" in features.columns
        assert features.loc[0, "bath_shared"] == 1
        assert features.loc[0, "has_dishwasher"] == 1
        return np.array([math.log(300.0)])


def artefact_fictif():
    colonnes_dummy = [
        "room_type_Private room",
        "neighbourhood_cleansed_Centrum-West",
        "property_type_Private room",
    ]
    return {
        "model": FauxModele(),
        "feature_columns": service.COLONNES_NUM + colonnes_dummy,
        "property_type_top8": ["Private room"],
        "category_values": {
            "room_type": ["Private room", "Entire home/apt"],
            "neighbourhood_cleansed": ["Centrum-West"],
            "property_type": ["Private room", "Entire home/apt", "Other"],
        },
        "factor": 1.4,
        "sklearn_version": None,
        "model_name": "Faux Gradient Boosting",
    }


def test_predict_retourne_prix_et_fourchette(monkeypatch):
    monkeypatch.setattr(service, "load_bundle", artefact_fictif)
    client = TestClient(service.app)
    payload = {
        "accommodates": 2,
        "room_type": "Private room",
        "neighbourhood_cleansed": "Centrum-West",
        "property_type": "Private room",
        "bathrooms_text": "1 shared bath",
        "amenities": ["Wifi", "Dishwasher"],
        "latitude": 52.3731,
        "longitude": 4.8932,
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 200
    result = response.json()
    assert result["estimated_price_eur"] == 300.0
    assert result["interval_low_eur"] == round(300 / 1.4, 2)
    assert result["interval_high_eur"] == 420.0
    assert result["currency"] == "EUR"
    assert result["model"] == "Faux Gradient Boosting"


def test_champs_inconnus_sont_signales(monkeypatch):
    monkeypatch.setattr(service, "load_bundle", artefact_fictif)
    client = TestClient(service.app)
    payload = {
        "accommodates": 2,
        "room_type": "Room type not in training",
        "neighbourhood_cleansed": "New neighbourhood",
        "property_type": "Private room",
        "bathrooms_text": "1 shared bath",
        "amenities": ["Dishwasher"],
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 200
    warnings = " ".join(response.json()["warnings"])
    assert "room_type inconnue" in warnings
    assert "neighbourhood_cleansed inconnue" in warnings
