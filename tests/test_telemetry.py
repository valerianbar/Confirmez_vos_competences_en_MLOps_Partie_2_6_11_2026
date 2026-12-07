"""Métriques OpenTelemetry, lues en mémoire (InMemoryMetricReader) : aucun Collector nécessaire."""

import numpy as np
import pytest
from opentelemetry.metrics import NoOpMeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader

from api.drift import DriftMonitor
from api.monitoring import PredictionLogger
from api.telemetry import SCORE_BUCKETS, ScoringTelemetry, build_meter_provider, otlp_enabled


def points(reader: InMemoryMetricReader, name: str) -> list:
    data = reader.get_metrics_data()
    if data is None:
        return []
    return [
        point
        for resource in data.resource_metrics
        for scope in resource.scope_metrics
        for metric in scope.metrics
        if metric.name == name
        for point in metric.data.data_points
    ]


def test_export_seulement_si_un_collector_est_configure(monkeypatch):
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    monkeypatch.delenv("OTEL_SDK_DISABLED", raising=False)
    assert not otlp_enabled()
    assert isinstance(build_meter_provider(), NoOpMeterProvider)  # tests, CI, lancement local
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://otel-collector:4318")
    assert otlp_enabled()
    monkeypatch.setenv("OTEL_SDK_DISABLED", "true")
    assert not otlp_enabled()


def test_metriques_des_predictions():
    reader = InMemoryMetricReader()
    telemetry = ScoringTelemetry(build_meter_provider([reader]))
    telemetry.record_prediction(score=0.3, refused=False, latency_ms=12.0, model_version="2", source="payload")
    telemetry.record_prediction(score=0.7, refused=True, latency_ms=20.0, model_version="2", source="client_id")

    counts = {p.attributes["decision"]: p.value for p in points(reader, "scoring.predictions")}
    assert counts == {"accordé": 1, "refusé": 1}
    [score] = points(reader, "scoring.score")
    assert score.count == 2 and score.sum == pytest.approx(1.0)
    assert list(score.explicit_bounds) == SCORE_BUCKETS
    [latency] = points(reader, "scoring.inference.duration")
    assert latency.sum == pytest.approx(32.0)
    assert points(reader, "scoring.drift.psi") == []  # pas de moniteur de dérive attaché


def test_jauges_de_derive(tmp_path, drift_reference, log_predictions):
    logger = PredictionLogger(tmp_path / "predictions.db")
    rng = np.random.default_rng(2)
    log_predictions(logger, rng.normal(2, 1, 150), rng.choice(["a", "b"], 150, p=[0.7, 0.3]), rng.beta(2, 5, 150))

    reader = InMemoryMetricReader()
    telemetry = ScoringTelemetry(build_meter_provider([reader]))
    telemetry.attach(DriftMonitor(drift_reference, ["x", "c"], logger))

    psi = {p.attributes["feature"]: p.value for p in points(reader, "scoring.drift.psi")}
    assert set(psi) == {"x", "c"}
    assert psi["x"] > 0.25 > psi["c"]
    [window] = points(reader, "scoring.drift.window")
    assert window.value == 150
    assert len(points(reader, "scoring.drift.score_psi")) == 1


def test_l_api_enregistre_les_predictions_servies(api):
    reader = InMemoryMetricReader()
    api.app.state.telemetry = ScoringTelemetry(build_meter_provider([reader]))
    assert api.post("/predict", json={"features": {"EXT_SOURCE_2": 0.5}}).status_code == 200
    assert api.post("/predict", json={"features": {"EXT_SOURCE_2": 2}}).status_code == 422  # non comptée
    assert sum(p.value for p in points(reader, "scoring.predictions")) == 1
