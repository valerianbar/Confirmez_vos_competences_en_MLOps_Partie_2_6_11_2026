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


def test_temps_d_execution_par_fonction(api):
    """Le décorateur @timed publie la durée de chaque fonction du projet appelée par la requête."""
    from api.timing import use_histogram

    reader = InMemoryMetricReader()
    telemetry = ScoringTelemetry(build_meter_provider([reader]))
    use_histogram(telemetry.function_duration)
    try:
        assert api.post("/predict", json={"features": {"EXT_SOURCE_2": 0.5}}).status_code == 200
    finally:
        use_histogram(api.app.state.telemetry.function_duration)
    calls = {p.attributes["function"]: p.count for p in points(reader, "scoring.function.duration")}
    for function in ("_payload_frame", "_score_and_log", "ScoringModel.predict_proba", "preprocess",
                     "ScoringModel._catboost_predict", "PredictionLogger.log"):
        assert calls[function] == 1, function
    durations = {p.attributes["function"]: p.sum for p in points(reader, "scoring.function.duration")}
    # Fonctions imbriquées : l'englobante dure au moins autant que ce qu'elle appelle.
    assert durations["ScoringModel.predict_proba"] >= durations["preprocess"] + durations["ScoringModel._catboost_predict"]


def test_timed_sans_histogramme_et_avec_exception():
    from api.timing import timed, use_histogram

    recorded = []

    class Histogram:
        def record(self, amount, attributes=None):
            recorded.append((amount, attributes))

    @timed
    def boom():
        raise ValueError("erreur")

    use_histogram(None)
    with pytest.raises(ValueError):
        boom()
    assert recorded == []  # pas d'histogramme branché : simple appel

    use_histogram(Histogram())
    try:
        with pytest.raises(ValueError):
            boom()
    finally:
        use_histogram(None)
    [(amount, attributes)] = recorded  # mesurée même en cas d'exception
    assert amount >= 0 and attributes == {"function": "test_timed_sans_histogramme_et_avec_exception.<locals>.boom"}


def test_consommation_cpu_et_memoire_du_processus():
    """L'instrumentation système publie CPU, mémoire et threads du processus de l'API."""
    from opentelemetry.instrumentation.system_metrics import SystemMetricsInstrumentor

    from api.telemetry import instrument_system_metrics

    assert instrument_system_metrics(build_meter_provider()) is False  # export désactivé : rien

    reader = InMemoryMetricReader()
    try:
        assert instrument_system_metrics(build_meter_provider([reader])) is True
        sum(i * i for i in range(200_000))  # un peu de calcul
        cpu = {p.attributes["type"]: p.value for p in points(reader, "process.cpu.time")}
        assert set(cpu) == {"user", "system"} and cpu["user"] > 0
        [memory] = points(reader, "process.memory.usage")
        assert memory.value > 10 * 2**20  # au moins 10 Mio de mémoire physique
        [threads] = points(reader, "process.thread.count")
        assert threads.value >= 1
        [utilization] = points(reader, "process.cpu.utilization")
        assert 0 <= utilization.value <= 1  # part de tous les cœurs de la machine
    finally:
        SystemMetricsInstrumentor().uninstrument()
