import math

import pytest

from api.schemas import EXAMPLE_FEATURES

CLIENT_ID = 100001  # première ligne de application_test.csv


def test_health(api):
    body = api.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_name"] == "home_credit_default_cat"
    assert body["clients_loaded"] == 20


def test_model_info(api):
    body = api.get("/model", params={"top": 5}).json()
    assert body["threshold"] == pytest.approx(0.52)
    assert body["n_features"] == 242
    assert len(body["global_importance"]) == 5
    assert body["global_importance"][0]["feature"] == "EXT_SOURCE_3"
    assert "F" in body["categories"]["CODE_GENDER"]


def test_liste_et_detail_client(api):
    ids = api.get("/clients", params={"limit": 5}).json()
    assert ids["total"] == 20 and ids["ids"][0] == CLIENT_ID and len(ids["ids"]) == 5
    assert len(api.get("/clients", params={"limit": 3, "random": True}).json()["ids"]) == 3

    client = api.get(f"/clients/{CLIENT_ID}").json()
    assert client["features"]["CODE_GENDER"] == "F"
    assert client["features"]["OWN_CAR_AGE"] is None  # NaN -> null
    assert api.get("/clients/1").status_code == 404


def test_prediction_client(api):
    body = api.get(f"/clients/{CLIENT_ID}/predict").json()
    assert 0 <= body["score"] <= 1
    assert body["refused"] == (body["score"] >= body["threshold"])
    assert body["decision"] == ("refusé" if body["refused"] else "accordé")
    assert api.get("/clients/1/predict").status_code == 404


def test_prediction_payload_identique_au_client(api):
    """Le même client donne le même score par son id ou par ses variables brutes."""
    features = api.get(f"/clients/{CLIENT_ID}").json()["features"]
    by_id = api.get(f"/clients/{CLIENT_ID}/predict").json()
    by_payload = api.post("/predict", json={"client_id": CLIENT_ID, "features": features}).json()
    assert by_payload["score"] == pytest.approx(by_id["score"], abs=1e-12)
    assert by_payload["n_missing"] == by_id["n_missing"]


def test_prediction_exemple_partiel(api):
    body = api.post("/predict", json={"features": EXAMPLE_FEATURES}).json()
    assert 0 <= body["score"] <= 1
    assert body["warnings"] == []
    assert body["n_missing"] > 0


def test_validation_des_entrees(api):
    r = api.post("/predict", json={"features": {"FOO": 1, "AMT_CREDIT": "beaucoup", "CODE_GENDER": 1}})
    assert r.status_code == 422
    detail = " ".join(r.json()["detail"])
    assert "FOO" in detail and "AMT_CREDIT" in detail and "CODE_GENDER" in detail

    warned = api.post("/predict", json={"features": {"CODE_GENDER": "Z"}}).json()
    assert any("CODE_GENDER" in w for w in warned["warnings"])


def test_explication_additive(api):
    """base + somme des contributions SHAP = log-odds du score."""
    body = api.get(f"/clients/{CLIENT_ID}/explain", params={"top": 5}).json()
    assert len(body["contributions"]) == 5
    total = body["base_value"] + sum(c["contribution"] for c in body["contributions"]) + body["others"]
    assert 1 / (1 + math.exp(-total)) == pytest.approx(body["score"], abs=1e-9)
    magnitudes = [abs(c["contribution"]) for c in body["contributions"]]
    assert magnitudes == sorted(magnitudes, reverse=True)

    posted = api.post("/explain", json={"features": EXAMPLE_FEATURES}).json()
    assert len(posted["contributions"]) == 10


def test_population(api):
    numeric = api.get("/population/EXT_SOURCE_2", params={"bins": 5}).json()
    assert numeric["kind"] == "numeric" and len(numeric["labels"]) == 5
    assert sum(numeric["repaid_share"]) == pytest.approx(1)

    categorical = api.get("/population/CODE_GENDER").json()
    assert categorical["kind"] == "categorical"
    assert set(categorical["labels"]) <= {"F", "M"}
    assert api.get("/population/INCONNUE").status_code == 404
    assert api.get("/population/TARGET").status_code == 404


def test_monitoring(api):
    assert api.get("/monitoring/summary").json()["n_predictions"] == 0
    api.get(f"/clients/{CLIENT_ID}/predict")
    api.post("/predict", json={"features": EXAMPLE_FEATURES})
    api.get(f"/clients/{CLIENT_ID}/explain")  # une explication n'est pas journalisée

    summary = api.get("/monitoring/summary").json()
    assert summary["n_predictions"] == 2
    assert summary["by_source"] == {"client_id": 1, "payload": 1}
    assert summary["latency_ms"]["p95"] > 0

    logs = api.get("/monitoring/predictions").json()
    assert [row["source"] for row in logs] == ["payload", "client_id"]
    assert logs[1]["client_id"] == CLIENT_ID

    assert api.delete("/monitoring/predictions").json() == {"deleted": 2}
