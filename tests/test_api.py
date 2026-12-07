"""Tests des routes de l'API : chaque réponse est validée par son schéma Pydantic."""

import math

import pytest

from api.schemas import (
    EXAMPLE_FEATURES,
    ClientListResponse,
    ClientResponse,
    DriftDistributionResponse,
    DriftResponse,
    ExplanationResponse,
    HealthResponse,
    ModelInfoResponse,
    MonitoringSummary,
    PopulationResponse,
    PredictionResponse,
)

CLIENT_ID = 100001  # première ligne de application_test.csv


def test_health(api):
    body = HealthResponse.model_validate(api.get("/health").json())
    assert body.model_name == "home_credit_default_cat"
    assert body.clients_loaded == 20


def test_model_info(api):
    body = ModelInfoResponse.model_validate(api.get("/model", params={"top": 5}).json())
    assert body.threshold == pytest.approx(0.52)
    assert body.n_features == 242
    assert len(body.global_importance) == 5
    assert body.global_importance[0]["feature"] == "EXT_SOURCE_3"
    assert "F" in body.categories["CODE_GENDER"]


def test_liste_et_detail_client(api):
    ids = ClientListResponse.model_validate(api.get("/clients", params={"limit": 5}).json())
    assert ids.total == 20 and ids.ids[0] == CLIENT_ID and len(ids.ids) == 5
    assert len(api.get("/clients", params={"limit": 3, "random": True}).json()["ids"]) == 3

    client = ClientResponse.model_validate(api.get(f"/clients/{CLIENT_ID}").json())
    assert client.features["CODE_GENDER"] == "F"
    assert client.features["OWN_CAR_AGE"] is None  # NaN -> null
    assert api.get("/clients/1").status_code == 404


def test_prediction_client(api):
    body = PredictionResponse.model_validate(api.get(f"/clients/{CLIENT_ID}/predict").json())
    assert 0 <= body.score <= 1
    assert body.refused == (body.score >= body.threshold)
    assert body.decision == ("refusé" if body.refused else "accordé")
    assert api.get("/clients/1/predict").status_code == 404


def test_prediction_payload_identique_au_client(api):
    """Le même client donne le même score par son id ou par ses variables brutes."""
    features = api.get(f"/clients/{CLIENT_ID}").json()["features"]
    by_id = PredictionResponse.model_validate(api.get(f"/clients/{CLIENT_ID}/predict").json())
    response = api.post("/predict", json={"client_id": CLIENT_ID, "features": features})
    by_payload = PredictionResponse.model_validate(response.json())
    assert by_payload.score == pytest.approx(by_id.score, abs=1e-12)
    assert by_payload.n_missing == by_id.n_missing


def test_prediction_exemple_partiel(api):
    body = PredictionResponse.model_validate(api.post("/predict", json={"features": EXAMPLE_FEATURES}).json())
    assert 0 <= body.score <= 1
    assert body.warnings == []
    assert body.n_missing > 0


@pytest.mark.parametrize(
    ("payload", "field"),
    [
        ({"features": {"FOO": 1}}, "FOO"),  # variable inconnue
        ({"features": {"AMT_CREDIT": "beaucoup"}}, "AMT_CREDIT"),  # mauvais type
        ({"features": {"CODE_GENDER": 1}}, "CODE_GENDER"),  # modalité non textuelle
        ({"features": {"EXT_SOURCE_2": 1.7}}, "EXT_SOURCE_2"),  # hors bornes
        ({"features": {"DAYS_BIRTH": 45}}, "DAYS_BIRTH"),  # âge en années au lieu de jours
        ({"client_id": -3, "features": {}}, "client_id"),
        ({"features": {}, "extra": True}, "extra"),
        ({}, "features"),  # corps incomplet
    ],
)
def test_entrees_invalides_rejetees_422(api, payload, field):
    response = api.post("/predict", json=payload)
    assert response.status_code == 422
    assert any(error["loc"][-1] == field for error in response.json()["detail"])


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity"])
def test_valeurs_non_finies_rejetees_422(api, literal):
    """NaN / Infinity (acceptés par le parseur JSON de Python) : 422 lisible, pas d'erreur 500."""
    response = api.post(
        "/predict",
        content=f'{{"features": {{"AMT_CREDIT": {literal}}}}}',
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 422
    [error] = response.json()["detail"]
    assert error["loc"][-1] == "AMT_CREDIT"
    assert error["input"] == str(float(literal))


def test_modalite_inconnue_avertissement(api):
    body = PredictionResponse.model_validate(api.post("/predict", json={"features": {"CODE_GENDER": "Z"}}).json())
    assert any("CODE_GENDER" in w for w in body.warnings)


def test_explication_additive(api):
    """base + somme des contributions SHAP = log-odds du score."""
    body = ExplanationResponse.model_validate(api.get(f"/clients/{CLIENT_ID}/explain", params={"top": 5}).json())
    assert len(body.contributions) == 5
    total = body.base_value + sum(c.contribution for c in body.contributions) + body.others
    assert 1 / (1 + math.exp(-total)) == pytest.approx(body.score, abs=1e-9)
    magnitudes = [abs(c.contribution) for c in body.contributions]
    assert magnitudes == sorted(magnitudes, reverse=True)

    posted = ExplanationResponse.model_validate(api.post("/explain", json={"features": EXAMPLE_FEATURES}).json())
    assert len(posted.contributions) == 10
    assert api.post("/explain", json={"features": {"EXT_SOURCE_1": -1}}).status_code == 422


def test_population(api):
    numeric = PopulationResponse.model_validate(api.get("/population/EXT_SOURCE_2", params={"bins": 5}).json())
    assert numeric.kind == "numeric" and len(numeric.labels) == 5
    assert sum(numeric.repaid_share) == pytest.approx(1)

    categorical = PopulationResponse.model_validate(api.get("/population/CODE_GENDER").json())
    assert categorical.kind == "categorical"
    assert set(categorical.labels) <= {"F", "M"}
    assert api.get("/population/INCONNUE").status_code == 404
    assert api.get("/population/TARGET").status_code == 404


def test_monitoring(api):
    assert MonitoringSummary.model_validate(api.get("/monitoring/summary").json()).n_predictions == 0
    api.get(f"/clients/{CLIENT_ID}/predict")
    api.post("/predict", json={"features": EXAMPLE_FEATURES})
    api.post("/predict", json={"features": {"FOO": 1}})  # rejetée : pas journalisée
    api.get(f"/clients/{CLIENT_ID}/explain")  # une explication n'est pas journalisée

    summary = MonitoringSummary.model_validate(api.get("/monitoring/summary").json())
    assert summary.n_predictions == 2
    assert summary.by_source == {"client_id": 1, "payload": 1}
    assert summary.latency_ms is not None and summary.latency_ms["p95"] > 0

    logs = api.get("/monitoring/predictions").json()
    assert [row["source"] for row in logs] == ["payload", "client_id"]
    assert logs[1]["client_id"] == CLIENT_ID

    assert api.delete("/monitoring/predictions").json() == {"deleted": 2}


def test_derive_des_variables(api):
    body = DriftResponse.model_validate(api.get("/monitoring/drift").json())
    assert body.n_current == 0 and len(body.features) == 20
    assert all(f.psi is None and f.status == "insuffisant" for f in body.features)

    ids = ClientListResponse.model_validate(api.get("/clients").json()).ids
    for _ in range(5):  # 5 x 20 clients = 100 prédictions, le minimum pour calculer le PSI
        for client_id in ids:
            api.get(f"/clients/{client_id}/predict")
    body = DriftResponse.model_validate(api.get("/monitoring/drift").json())
    assert body.n_current == 100
    assert all(f.psi is not None for f in body.features) and body.score_psi is not None
    psis = [f.psi for f in body.features]
    assert psis == sorted(psis, reverse=True)

    feature = body.features[0].feature
    dist = DriftDistributionResponse.model_validate(api.get(f"/monitoring/drift/{feature}").json())
    assert len(dist.labels) == len(dist.reference) == len(dist.current)
    assert dist.psi == pytest.approx(body.features[0].psi)

    assert api.get("/monitoring/drift/FOO").status_code == 404  # variable non suivie
    assert api.get("/monitoring/drift", params={"window": 10}).status_code == 422  # fenêtre < 100


def test_journal_limite_aux_variables_suivies(api):
    api.post("/predict", json={"features": EXAMPLE_FEATURES})
    _, features = api.app.state.logger.read_window(10)
    assert list(features.columns) == api.app.state.monitored_features  # 20 variables sur 120
    assert "SK_ID_CURR" not in features.columns
