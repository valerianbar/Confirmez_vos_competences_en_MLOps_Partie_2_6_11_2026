"""API FastAPI de scoring crédit — Home Credit Default Risk.

Lancer :  uv run uvicorn api.main:app --reload
Docs   :  http://localhost:8000/docs
"""

from __future__ import annotations

import math
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from api.config import get_settings
from api.drift import DRIFT_TOP_FEATURES, DRIFT_WINDOW, DriftMonitor
from api.model import ScoringModel
from api.monitoring import PSI_MIN_PREDICTIONS, PredictionLogger
from api.preprocessing import ID_COL, TARGET_COL
from api.schemas import (
    ClientListResponse,
    ClientResponse,
    Contribution,
    DriftDistributionResponse,
    DriftResponse,
    ExplanationResponse,
    HealthResponse,
    ModelInfoResponse,
    MonitoringSummary,
    PopulationResponse,
    PredictionResponse,
    PredictRequest,
    RawValue,
)
from api.telemetry import ScoringTelemetry, build_meter_provider, instrument_system_metrics
from api.timing import timed, use_histogram

# Métriques OpenTelemetry : exportées seulement si OTEL_EXPORTER_OTLP_ENDPOINT est défini.
telemetry = ScoringTelemetry(build_meter_provider())
instrument_system_metrics(telemetry.provider)  # CPU, mémoire et threads du processus


def _read_parquet(path: Path) -> pd.DataFrame | None:
    return pd.read_parquet(path) if path.exists() else None


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    app.state.model = ScoringModel(settings.model_dir)
    clients = _read_parquet(settings.clients_path)
    app.state.clients = clients.set_index(ID_COL) if clients is not None else None
    reference = _read_parquet(settings.reference_path)
    app.state.reference = reference
    app.state.logger = PredictionLogger(settings.predictions_db)
    # Dérive : les variables les plus importantes du modèle sont journalisées et suivies.
    app.state.monitored_features = list(app.state.model.global_importance().index[:DRIFT_TOP_FEATURES])
    app.state.drift = (
        DriftMonitor(reference, app.state.monitored_features, app.state.logger) if reference is not None else None
    )
    app.state.telemetry = telemetry
    telemetry.attach(app.state.drift)
    use_histogram(telemetry.function_duration)  # temps d'exécution des fonctions @timed
    yield
    telemetry.attach(None)
    use_histogram(None)


app = FastAPI(
    title="API Scoring Crédit — Home Credit",
    description=(
        "Prédit la probabilité de défaut d'un demandeur de crédit avec le modèle "
        "CatBoost « champion » du Model Registry MLflow, applique le seuil métier "
        "(coût FN = 10 × coût FP) et explique la décision (valeurs SHAP)."
    ),
    version="1.2.0",
    lifespan=lifespan,
    # Instrumentation OpenTelemetry native de FastAPI : métriques HTTP par route (sans traces).
    telemetry={
        "meter_provider": telemetry.provider,
        "tracing": False,
        "operation_spans": False,
        "logs": False,
        "exclude": lambda scope: scope.get("path") == "/health",  # appelée par le healthcheck Docker
    },
)


def _json_safe(value):
    """Remplace NaN / ±Infinity (non représentables en JSON strict) par leur texte."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_json_safe(item) for item in value]
    return value


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Erreur 422 standard de FastAPI, robuste aux NaN / Infinity envoyés dans le JSON.

    Pydantic les rejette (`allow_inf_nan=False`), mais le gestionnaire par défaut recopie la
    valeur reçue dans `input` et échoue à la sérialiser : le client recevait une erreur 500.
    """
    return JSONResponse(status_code=422, content={"detail": _json_safe(jsonable_encoder(exc.errors()))})


# --------------------------------------------------------------------------- helpers


def _model(request: Request) -> ScoringModel:
    return request.app.state.model


def _to_json_value(value) -> RawValue:
    """Convertit une valeur pandas/numpy en valeur JSON (NaN -> None)."""
    if value is None or (isinstance(value, float) and math.isnan(value)) or value is pd.NA:
        return None
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and math.isnan(value):
        return None
    return value if isinstance(value, str) else float(value)


@timed
def _client_frame(request: Request, client_id: int) -> pd.DataFrame:
    clients: pd.DataFrame | None = request.app.state.clients
    if clients is None:
        raise HTTPException(503, "Base clients absente : lancer scripts/export_model.py")
    if client_id not in clients.index:
        raise HTTPException(404, f"Client {client_id} introuvable")
    return clients.loc[[client_id]].reset_index(drop=True)


@timed
def _payload_frame(model: ScoringModel, application: BaseModel) -> tuple[pd.DataFrame, list[str]]:
    """Convertit une demande déjà validée par Pydantic en DataFrame d'une ligne.

    Types, bornes et variables inconnues sont contrôlés par ``CreditApplication``
    (erreur 422). Une modalité inconnue n'est qu'un avertissement : le modèle la
    traite comme une valeur manquante, comme à l'entraînement.
    """
    features = application.model_dump(exclude={ID_COL}, exclude_unset=True)
    categories = model.schema.categories
    warnings = [
        f"{key} : modalité « {value} » inconnue du modèle (traitée comme manquante)"
        for key, value in features.items()
        if key in categories and value is not None and value not in categories[key]
    ]
    return pd.DataFrame([features]), warnings


@timed
def _score_and_log(
    request: Request, frame: pd.DataFrame, client_id: int | None, source: str, warnings: list[str]
) -> PredictionResponse:
    model = _model(request)
    start = time.perf_counter()
    score = float(model.predict_proba(frame)[0])
    latency_ms = (time.perf_counter() - start) * 1000
    refused = model.is_refused(score)
    n_missing = int(frame.reindex(columns=model.schema.raw_columns).iloc[0].isna().sum())
    # Seules les variables suivies pour la dérive sont conservées (minimisation des données).
    monitored = frame.reindex(columns=request.app.state.monitored_features).iloc[0]

    request.app.state.logger.log(
        client_id=client_id,
        source=source,
        score=score,
        threshold=model.threshold,
        refused=refused,
        model_version=model.version,
        latency_ms=latency_ms,
        n_missing=n_missing,
        features={name: _to_json_value(value) for name, value in monitored.items()},
    )
    request.app.state.telemetry.record_prediction(
        score=score, refused=refused, latency_ms=latency_ms, model_version=model.version, source=source
    )
    return PredictionResponse(
        client_id=client_id,
        score=score,
        threshold=model.threshold,
        decision="refusé" if refused else "accordé",
        refused=refused,
        model_name=model.name,
        model_version=model.version,
        n_missing=n_missing,
        warnings=warnings,
    )


@timed
def _explain(request: Request, frame: pd.DataFrame, client_id: int | None, top: int) -> ExplanationResponse:
    model = _model(request)
    explanation = model.explain(frame)
    contributions = explanation.contributions
    row = frame.iloc[0]
    shown = contributions.head(top)
    return ExplanationResponse(
        client_id=client_id,
        score=float(model.predict_proba(frame)[0]),
        threshold=model.threshold,
        base_value=explanation.base_value,
        contributions=[
            Contribution(feature=f, value=_to_json_value(row.get(f)), contribution=float(c))
            for f, c in shown.items()
        ],
        others=float(contributions.iloc[top:].sum()),
    )


# --------------------------------------------------------------------------- routes


@app.get("/", include_in_schema=False)
def root() -> dict:
    return {"message": "API Scoring Crédit — voir /docs"}


@app.get("/health", response_model=HealthResponse, tags=["Service"])
def health(request: Request) -> HealthResponse:
    model = _model(request)
    clients, reference = request.app.state.clients, request.app.state.reference
    return HealthResponse(
        status="ok",
        model_name=model.name,
        model_version=model.version,
        clients_loaded=0 if clients is None else len(clients),
        reference_loaded=0 if reference is None else len(reference),
    )


@app.get("/model", response_model=ModelInfoResponse, tags=["Service"])
def model_info(request: Request, top: int = Query(15, ge=1, le=100)) -> ModelInfoResponse:
    model = _model(request)
    meta = model.metadata
    importance = model.global_importance().head(top)
    return ModelInfoResponse(
        model_name=model.name,
        model_version=model.version,
        alias=meta["alias"],
        threshold=model.threshold,
        n_features=len(model.schema.feature_columns),
        registry_run_id=meta.get("registry_run_id"),
        source_run_id=meta.get("source_run_id"),
        exported_at=meta["exported_at"],
        metrics={k: float(v) for k, v in meta.get("metrics", {}).items()},
        params={k: str(v) for k, v in meta.get("params", {}).items()},
        global_importance=[{"feature": f, "importance": float(v)} for f, v in importance.items()],
        categories=model.schema.categories,
        numeric_features=model.schema.numeric_columns,
    )


@app.get("/clients", response_model=ClientListResponse, tags=["Clients"])
def list_clients(
    request: Request,
    limit: int = Query(20, ge=1, le=1000),
    random: bool = Query(False, description="Tirer des identifiants au hasard"),
) -> ClientListResponse:
    clients: pd.DataFrame | None = request.app.state.clients
    if clients is None:
        raise HTTPException(503, "Base clients absente : lancer scripts/export_model.py")
    ids = clients.index.to_numpy()
    if random:
        ids = np.random.default_rng().choice(ids, size=min(limit, len(ids)), replace=False)
    return ClientListResponse(total=len(clients), ids=[int(i) for i in ids[:limit]])


@app.get("/clients/{client_id}", response_model=ClientResponse, tags=["Clients"])
def get_client(request: Request, client_id: int) -> ClientResponse:
    row = _client_frame(request, client_id).iloc[0]
    return ClientResponse(client_id=client_id, features={k: _to_json_value(v) for k, v in row.items()})


@app.get("/clients/{client_id}/predict", response_model=PredictionResponse, tags=["Scoring"])
def predict_client(request: Request, client_id: int) -> PredictionResponse:
    """Score un client connu de la base (application_test)."""
    return _score_and_log(request, _client_frame(request, client_id), client_id, "client_id", [])


@app.get("/clients/{client_id}/explain", response_model=ExplanationResponse, tags=["Scoring"])
def explain_client(request: Request, client_id: int, top: int = Query(10, ge=1, le=50)) -> ExplanationResponse:
    """Principales variables qui expliquent le score du client (SHAP)."""
    return _explain(request, _client_frame(request, client_id), client_id, top)


@app.post("/predict", response_model=PredictionResponse, tags=["Scoring"])
def predict(request: Request, body: PredictRequest) -> PredictionResponse:
    """Score une demande de crédit brute (variables de application_test.csv)."""
    frame, warnings = _payload_frame(_model(request), body.features)
    return _score_and_log(request, frame, body.client_id, "payload", warnings)


@app.post("/explain", response_model=ExplanationResponse, tags=["Scoring"])
def explain(request: Request, body: PredictRequest, top: int = Query(10, ge=1, le=50)) -> ExplanationResponse:
    frame, _ = _payload_frame(_model(request), body.features)
    return _explain(request, frame, body.client_id, top)


@app.get("/population/{feature}", response_model=PopulationResponse, tags=["Analyse"])
def population(request: Request, feature: str, bins: int = Query(30, ge=5, le=100)) -> PopulationResponse:
    """Distribution d'une variable dans la population de référence, selon le remboursement."""
    reference: pd.DataFrame | None = request.app.state.reference
    if reference is None:
        raise HTTPException(503, "Référence absente : lancer scripts/export_model.py")
    if feature not in reference.columns or feature in (ID_COL, TARGET_COL):
        raise HTTPException(404, f"Variable inconnue : {feature}")

    data = reference[[feature, TARGET_COL]].dropna()
    if feature == "DAYS_EMPLOYED":
        data = data[data[feature] != 365243]
    target = data[TARGET_COL].astype(int)

    if pd.api.types.is_numeric_dtype(data[feature]):
        values = data[feature].astype(float)
        low, high = values.quantile([0.01, 0.99])
        if low == high:
            low, high = values.min(), values.max() + 1e-9
        edges = np.linspace(low, high, bins + 1)
        groups = pd.cut(values.clip(low, high), edges, include_lowest=True, labels=False).astype(int)
        labels = [f"{(a + b) / 2:.6g}" for a, b in zip(edges[:-1], edges[1:])]
        index = range(bins)
        kind, edges_out = "numeric", edges.tolist()
    else:
        groups = data[feature].astype(str)
        index = groups.value_counts().index
        labels = [str(i) for i in index]
        kind, edges_out = "categorical", None

    counts = pd.crosstab(groups, target).reindex(index=index, columns=[0, 1], fill_value=0)
    totals = counts.sum(axis=1)
    return PopulationResponse(
        feature=feature,
        kind=kind,
        labels=labels,
        edges=edges_out,
        repaid_share=(counts[0] / max(counts[0].sum(), 1)).tolist(),
        default_share=(counts[1] / max(counts[1].sum(), 1)).tolist(),
        default_rate=[float(d / t) if t else None for d, t in zip(counts[1], totals)],
        overall_default_rate=float(target.mean()),
        n_reference=int(len(data)),
    )


@app.get("/monitoring/summary", response_model=MonitoringSummary, tags=["Monitoring"])
def monitoring_summary(request: Request) -> MonitoringSummary:
    """Volume, taux de refus, latence et dérive du score (PSI) des prédictions servies."""
    reference: pd.DataFrame | None = request.app.state.reference
    ref_scores = reference["SCORE"].to_numpy() if reference is not None else None
    return MonitoringSummary(**request.app.state.logger.summary(ref_scores))


def _drift(request: Request) -> DriftMonitor:
    drift: DriftMonitor | None = request.app.state.drift
    if drift is None:
        raise HTTPException(503, "Référence absente : lancer scripts/export_model.py")
    return drift


@app.get("/monitoring/drift", response_model=DriftResponse, tags=["Monitoring"])
def monitoring_drift(
    request: Request, window: int = Query(DRIFT_WINDOW, ge=PSI_MIN_PREDICTIONS, le=10_000)
) -> DriftResponse:
    """Dérive des variables d'entrée suivies et du score (PSI) sur les `window` dernières prédictions."""
    report = _drift(request).report(window)
    return DriftResponse.model_validate(report, from_attributes=True)


@app.get("/monitoring/drift/{feature}", response_model=DriftDistributionResponse, tags=["Monitoring"])
def monitoring_drift_feature(
    request: Request, feature: str, window: int = Query(DRIFT_WINDOW, ge=PSI_MIN_PREDICTIONS, le=10_000)
) -> DriftDistributionResponse:
    """Répartition d'une variable suivie par classe : référence d'entraînement vs production."""
    drift = _drift(request)
    if feature not in drift.features:
        raise HTTPException(404, f"Variable non suivie : {feature} (suivies : {', '.join(drift.features)})")
    return DriftDistributionResponse(**drift.distribution(feature, window))


@app.get("/monitoring/predictions", tags=["Monitoring"])
def monitoring_predictions(request: Request, limit: int = Query(500, ge=1, le=10_000)) -> list[dict]:
    """Dernières prédictions journalisées (les plus récentes d'abord)."""
    logs = request.app.state.logger.read(limit)
    return logs.astype(object).where(logs.notna(), None).to_dict(orient="records")


@app.delete("/monitoring/predictions", tags=["Monitoring"])
def monitoring_clear(request: Request) -> dict:
    """Vide le journal des prédictions."""
    return {"deleted": request.app.state.logger.clear()}
