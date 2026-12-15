"""Métriques OpenTelemetry de l'API : prédictions, scores, latence et dérive (PSI).

L'export (OTLP/HTTP vers un OpenTelemetry Collector) n'est activé que si la variable
`OTEL_EXPORTER_OTLP_ENDPOINT` est définie, par exemple `http://otel-collector:4318` dans
docker compose. Sinon les instruments ne font rien : tests, CI et lancement local sans
infrastructure ne sont pas affectés.

Métriques émises (noms Prometheus après passage par le Collector) :
- scoring.predictions          -> scoring_predictions_total{decision, source, model_version}
- scoring.score                -> scoring_score_bucket / _sum / _count
- scoring.inference.duration   -> scoring_inference_duration_milliseconds_bucket / _sum / _count
- scoring.drift.psi            -> scoring_drift_psi{feature}
- scoring.drift.score_psi      -> scoring_drift_score_psi
- scoring.drift.window         -> scoring_drift_window
- scoring.function.duration    -> scoring_function_duration_milliseconds_bucket{function}  (@timed)
FastAPI ajoute ses métriques HTTP (http.server.request.duration, par route et code de retour).

Consommation du processus de l'API (instrumentation standard `opentelemetry-instrumentation-system-metrics`,
lue avec psutil à chaque export) :
- process.cpu.time             -> process_cpu_time_seconds_total{type="user"|"system"}
                                  rate(...) = nombre de cœurs occupés (1 = un cœur à 100 %)
- process.cpu.utilization      -> process_cpu_utilization_ratio  (part de *tous* les cœurs de la machine)
- process.memory.usage         -> process_memory_usage_bytes      (mémoire physique, RSS)
- process.thread.count         -> process_thread_count
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Sequence

from opentelemetry.metrics import CallbackOptions, MeterProvider, NoOpMeterProvider, Observation
from opentelemetry.sdk.metrics import MeterProvider as SdkMeterProvider
from opentelemetry.sdk.metrics.export import MetricReader, PeriodicExportingMetricReader
from opentelemetry.sdk.metrics.view import ExplicitBucketHistogramAggregation, View
from opentelemetry.sdk.resources import Resource

from api.drift import DriftMonitor, DriftReport

SERVICE_NAME = "scoring-api"
SCORE_BUCKETS = [round(0.05 * i, 2) for i in range(1, 20)]  # probabilité de défaut : pas de 5 %
# Durée d'inférence (ms) : les classes par défaut (0, 5, 10, 25, 50, 75…) sont trop larges pour
# estimer un p95 de l'ordre de 20 à 40 ms.
LATENCY_BUCKETS_MS = [1, 2, 5, 10, 15, 20, 25, 30, 35, 40, 50, 60, 75, 100, 150, 250, 500, 1000]
# Fonctions du projet : de la fraction de milliseconde (écriture SQLite) à la seconde (SHAP, dérive).
FUNCTION_BUCKETS_MS = [0.1, 0.25, 0.5, 1, 2, 5, 10, 15, 20, 25, 30, 40, 50, 75, 100, 150, 250, 500, 1000, 2500]


# Mesures retenues parmi celles de l'instrumentation système : le processus de l'API seulement.
# Les métriques `system.*` décriraient la machine (dans Docker : la VM partagée par tous les conteneurs).
SYSTEM_METRICS: dict[str, list[str] | None] = {
    "process.cpu.time": ["user", "system"],
    "process.cpu.utilization": None,
    "process.memory.usage": None,
    "process.thread.count": None,
}


def otlp_enabled() -> bool:
    return bool(os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")) and os.getenv("OTEL_SDK_DISABLED", "").lower() != "true"


def build_meter_provider(readers: Sequence[MetricReader] | None = None) -> MeterProvider:
    """MeterProvider du SDK si un export est configuré (ou des `readers` fournis, en test), sinon no-op."""
    if readers is None:
        if not otlp_enabled():
            return NoOpMeterProvider()
        from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter

        readers = [PeriodicExportingMetricReader(OTLPMetricExporter())]  # période : OTEL_METRIC_EXPORT_INTERVAL
    return SdkMeterProvider(
        resource=Resource.create({"service.name": os.getenv("OTEL_SERVICE_NAME", SERVICE_NAME)}),
        metric_readers=list(readers),
        views=[
            View(instrument_name="scoring.score", aggregation=ExplicitBucketHistogramAggregation(SCORE_BUCKETS)),
            View(
                instrument_name="scoring.inference.duration",
                aggregation=ExplicitBucketHistogramAggregation(LATENCY_BUCKETS_MS),
            ),
            View(
                instrument_name="scoring.function.duration",
                aggregation=ExplicitBucketHistogramAggregation(FUNCTION_BUCKETS_MS),
            ),
        ],
    )


def instrument_system_metrics(provider: MeterProvider) -> bool:
    """Publie CPU, mémoire et threads du processus via `provider` ; rien si l'export est désactivé.

    L'instrumenteur est un singleton qui ne se branche qu'une fois par processus (l'API l'appelle à
    l'import de `api.main`). Renvoie True s'il vient d'être branché.
    """
    if isinstance(provider, NoOpMeterProvider):
        return False
    from opentelemetry.instrumentation.system_metrics import SystemMetricsInstrumentor

    instrumentor = SystemMetricsInstrumentor(config=SYSTEM_METRICS)
    if instrumentor.is_instrumented_by_opentelemetry:
        return False
    instrumentor.instrument(meter_provider=provider)
    return True


class ScoringTelemetry:
    """Instruments métier de l'API. La dérive est observée (lue) à chaque export des métriques."""

    def __init__(self, provider: MeterProvider):
        self.provider = provider
        self._drift: DriftMonitor | None = None
        meter = provider.get_meter("api.scoring")
        self._predictions = meter.create_counter(
            "scoring.predictions", description="Prédictions servies, par décision et par source"
        )
        self._score = meter.create_histogram("scoring.score", description="Probabilité de défaut prédite")
        self._latency = meter.create_histogram(
            "scoring.inference.duration", unit="ms", description="Durée d'inférence du modèle"
        )
        # Alimenté par le décorateur @timed (api/timing.py), attribut `function`.
        self.function_duration = meter.create_histogram(
            "scoring.function.duration", unit="ms", description="Temps d'exécution de chaque fonction du projet"
        )
        meter.create_observable_gauge(
            "scoring.drift.psi",
            callbacks=[self._observe_features],
            description="PSI de chaque variable suivie : référence d'entraînement vs dernières prédictions",
        )
        meter.create_observable_gauge(
            "scoring.drift.score_psi",
            callbacks=[self._observe_score],
            description="PSI du score : référence d'entraînement vs dernières prédictions",
        )
        meter.create_observable_gauge(
            "scoring.drift.window",
            callbacks=[self._observe_window],
            description="Nombre de prédictions dans la fenêtre de calcul de la dérive",
        )

    def attach(self, drift: DriftMonitor | None) -> None:
        self._drift = drift

    def record_prediction(
        self, *, score: float, refused: bool, latency_ms: float, model_version: str, source: str
    ) -> None:
        decision = "refusé" if refused else "accordé"
        self._predictions.add(1, {"decision": decision, "source": source, "model_version": model_version})
        self._score.record(score, {"model_version": model_version})
        self._latency.record(latency_ms, {"model_version": model_version})

    def _report(self) -> DriftReport | None:
        return None if self._drift is None else self._drift.cached_report()

    def _observe_features(self, options: CallbackOptions) -> Iterable[Observation]:
        report = self._report()
        if report is None:
            return []
        return [Observation(f.psi, {"feature": f.feature}) for f in report.features if f.psi is not None]

    def _observe_score(self, options: CallbackOptions) -> Iterable[Observation]:
        report = self._report()
        return [] if report is None or report.score_psi is None else [Observation(report.score_psi)]

    def _observe_window(self, options: CallbackOptions) -> Iterable[Observation]:
        report = self._report()
        return [] if report is None else [Observation(report.n_current)]
