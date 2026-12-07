"""Tests du schéma Pydantic des demandes de crédit (CreditApplication / PredictRequest)."""

import json

import pandas as pd
import pytest
from pydantic import ValidationError

from api.preprocessing import DAYS_EMPLOYED_ANOMALY
from api.schemas import (
    EXAMPLE_FEATURES,
    FEATURE_SCHEMA,
    CreditApplication,
    PredictRequest,
    numeric_bounds,
)


def _error_fields(exc: ValidationError) -> set[str]:
    return {str(error["loc"][-1]) for error in exc.errors()}


def test_schema_aligne_sur_le_modele():
    """Le schéma expose exactement les variables brutes utilisées par le modèle (+ l'identifiant)."""
    expected = set(FEATURE_SCHEMA.raw_columns) | {"SK_ID_CURR"}
    assert set(CreditApplication.model_fields) == expected
    assert all(not field.is_required() for field in CreditApplication.model_fields.values())


def test_demandes_valides():
    assert CreditApplication.model_validate(EXAMPLE_FEATURES).CODE_GENDER == "F"
    empty = CreditApplication.model_validate({})  # tout est facultatif
    assert empty.AMT_CREDIT is None
    assert CreditApplication.model_validate({"CNT_CHILDREN": 2}).CNT_CHILDREN == 2.0  # int accepté
    assert CreditApplication.model_validate({"DAYS_EMPLOYED": DAYS_EMPLOYED_ANOMALY}).DAYS_EMPLOYED == DAYS_EMPLOYED_ANOMALY
    assert CreditApplication.model_validate({"CODE_GENDER": "Z"}).CODE_GENDER == "Z"  # avertissement côté API


def test_vrais_clients_acceptes(clients_raw):
    """Les demandes réelles (fixtures de application_test.csv) passent toutes la validation."""
    records = clients_raw.astype(object).where(clients_raw.notna(), None).to_dict(orient="records")
    for record in records:
        CreditApplication.model_validate(record)


@pytest.mark.parametrize(
    ("payload", "field"),
    [
        ({"AMT_CREDIT": "1000"}, "AMT_CREDIT"),  # strict : pas de conversion de chaîne
        ({"AMT_CREDIT": True}, "AMT_CREDIT"),  # un booléen n'est pas un montant
        ({"AMT_CREDIT": -1}, "AMT_CREDIT"),
        ({"AMT_CREDIT": float("nan")}, "AMT_CREDIT"),
        ({"AMT_CREDIT": float("inf")}, "AMT_CREDIT"),
        ({"EXT_SOURCE_3": 1.01}, "EXT_SOURCE_3"),
        ({"EXT_SOURCE_1": -0.1}, "EXT_SOURCE_1"),
        ({"FLAG_MOBIL": 2}, "FLAG_MOBIL"),
        ({"DAYS_BIRTH": 12000}, "DAYS_BIRTH"),  # jours positifs
        ({"DAYS_BIRTH": -40000}, "DAYS_BIRTH"),  # plus de 100 ans
        ({"DAYS_EMPLOYED": 120}, "DAYS_EMPLOYED"),  # positif mais pas l'anomalie 365243
        ({"HOUR_APPR_PROCESS_START": 24}, "HOUR_APPR_PROCESS_START"),
        ({"CODE_GENDER": 1}, "CODE_GENDER"),  # strict : une modalité est une chaîne
        ({"TARGET": 1}, "TARGET"),  # la cible n'est pas une entrée
        ({"FOO": "bar"}, "FOO"),
    ],
)
def test_demandes_invalides(payload, field):
    with pytest.raises(ValidationError) as exc:
        CreditApplication.model_validate(payload)
    assert field in _error_fields(exc.value)


def test_plusieurs_erreurs_signalees_ensemble():
    with pytest.raises(ValidationError) as exc:
        CreditApplication.model_validate({"AMT_CREDIT": -5, "EXT_SOURCE_2": 3, "FOO": 1})
    assert _error_fields(exc.value) == {"AMT_CREDIT", "EXT_SOURCE_2", "FOO"}


def test_validation_depuis_json():
    """Chemin réel de FastAPI : un entier JSON est accepté pour un float, une chaîne non."""
    assert CreditApplication.model_validate_json('{"AMT_CREDIT": 1000}').AMT_CREDIT == 1000.0
    with pytest.raises(ValidationError):
        CreditApplication.model_validate_json('{"AMT_CREDIT": "1000"}')


def test_predict_request():
    request = PredictRequest.model_validate({"client_id": 100001, "features": EXAMPLE_FEATURES})
    assert request.client_id == 100001
    with pytest.raises(ValidationError):
        PredictRequest.model_validate({"client_id": -1, "features": {}})
    with pytest.raises(ValidationError):
        PredictRequest.model_validate({"client_id": 1})  # features obligatoire


def test_bornes_documentees_dans_openapi():
    """Les contraintes apparaissent dans le JSON Schema (donc dans /docs)."""
    schema = json.dumps(CreditApplication.model_json_schema())
    properties = CreditApplication.model_json_schema()["properties"]
    ext = properties["EXT_SOURCE_1"]["anyOf"][0]
    assert ext["minimum"] == 0 and ext["maximum"] == 1
    assert "Higher education" in properties["NAME_EDUCATION_TYPE"]["description"]
    assert '"additionalProperties": false' in schema


def test_bornes_coherentes_avec_les_donnees(clients_raw):
    """Chaque borne est respectée par les vraies valeurs des fixtures."""
    for name in FEATURE_SCHEMA.numeric_columns:
        values = pd.to_numeric(clients_raw[name], errors="coerce").dropna()
        if name == "DAYS_EMPLOYED":
            values = values[values != DAYS_EMPLOYED_ANOMALY]
        bounds = numeric_bounds(name)
        if "ge" in bounds:
            assert (values >= bounds["ge"]).all(), name
        if "le" in bounds:
            assert (values <= bounds["le"]).all(), name
