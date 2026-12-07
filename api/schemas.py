"""Schémas Pydantic des requêtes et réponses de l'API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

RawValue = float | str | None

# Variables principales du client 100001 (application_test.csv), pour la doc Swagger
EXAMPLE_FEATURES: dict[str, RawValue] = {
    "NAME_CONTRACT_TYPE": "Cash loans",
    "CODE_GENDER": "F",
    "FLAG_OWN_CAR": "N",
    "FLAG_OWN_REALTY": "Y",
    "CNT_CHILDREN": 0,
    "AMT_INCOME_TOTAL": 135000.0,
    "AMT_CREDIT": 568800.0,
    "AMT_ANNUITY": 20560.5,
    "AMT_GOODS_PRICE": 450000.0,
    "NAME_INCOME_TYPE": "Working",
    "NAME_EDUCATION_TYPE": "Higher education",
    "NAME_FAMILY_STATUS": "Married",
    "DAYS_BIRTH": -19241,
    "DAYS_EMPLOYED": -2329,
    "EXT_SOURCE_1": 0.7526,
    "EXT_SOURCE_2": 0.7897,
    "EXT_SOURCE_3": 0.1595,
}


class PredictRequest(BaseModel):
    """Demande de crédit brute : colonnes de ``application_test.csv``.

    Toutes les variables sont facultatives : une variable absente ou ``null`` est
    traitée comme manquante, comme à l'entraînement.
    """

    client_id: int | None = Field(None, description="Identifiant optionnel (SK_ID_CURR)")
    features: dict[str, RawValue] = Field(
        ..., description="Variables brutes de la demande", examples=[EXAMPLE_FEATURES]
    )


class PredictionResponse(BaseModel):
    client_id: int | None
    score: float = Field(..., description="Probabilité estimée de défaut (classe 1)")
    threshold: float = Field(..., description="Seuil métier : score >= seuil -> refus")
    decision: Literal["accordé", "refusé"]
    refused: bool
    model_name: str
    model_version: str
    n_missing: int = Field(..., description="Nombre de variables brutes manquantes")
    warnings: list[str] = []


class Contribution(BaseModel):
    feature: str
    value: RawValue = Field(..., description="Valeur brute de la variable pour ce client")
    contribution: float = Field(..., description="Contribution SHAP (log-odds) : > 0 augmente le risque")


class ExplanationResponse(BaseModel):
    client_id: int | None
    score: float
    threshold: float
    base_value: float = Field(..., description="Log-odds moyen du modèle (point de départ)")
    contributions: list[Contribution]
    others: float = Field(..., description="Somme des contributions des autres variables")


class ClientListResponse(BaseModel):
    total: int
    ids: list[int]


class ClientResponse(BaseModel):
    client_id: int
    features: dict[str, RawValue]


class HealthResponse(BaseModel):
    status: Literal["ok"]
    model_name: str
    model_version: str
    clients_loaded: int
    reference_loaded: int


class ModelInfoResponse(BaseModel):
    model_name: str
    model_version: str
    alias: str
    threshold: float
    n_features: int
    registry_run_id: str | None
    source_run_id: str | None
    exported_at: str
    metrics: dict[str, float]
    params: dict[str, str]
    global_importance: list[dict[str, float | str]]
    categories: dict[str, list[str]]
    numeric_features: list[str]


class PopulationResponse(BaseModel):
    feature: str
    kind: Literal["numeric", "categorical"]
    labels: list[str] = Field(..., description="Modalités, ou centres des classes pour une variable numérique")
    edges: list[float] | None = None
    repaid_share: list[float] = Field(..., description="Part des clients ayant remboursé dans chaque classe")
    default_share: list[float] = Field(..., description="Part des clients en défaut dans chaque classe")
    default_rate: list[float | None] = Field(..., description="Taux de défaut observé par classe")
    overall_default_rate: float
    n_reference: int


class MonitoringSummary(BaseModel):
    n_predictions: int
    refusal_rate: float | None
    mean_score: float | None
    latency_ms: dict[str, float] | None
    psi: float | None
    psi_status: str
    by_source: dict[str, int]
    by_model_version: dict[str, int]
    score_histogram: dict[str, list[float] | None]
