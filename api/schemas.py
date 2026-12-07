"""Schémas Pydantic des requêtes et réponses de l'API.

Le schéma d'une demande de crédit (``CreditApplication``) est construit à partir du
``metadata.json`` du modèle exporté : il contient exactement les variables brutes que
le modèle sait utiliser, avec leur type et des bornes de validité vérifiées sur les
données d'entraînement et de test.
"""

from __future__ import annotations

import json
import re
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, create_model, field_validator

from api.config import get_settings
from api.model import METADATA_FILE
from api.preprocessing import DAYS_EMPLOYED_ANOMALY, ID_COL, FeatureSchema

RawValue = float | str | None

MAX_AGE_DAYS = 36_500  # 100 ans


def numeric_bounds(name: str) -> dict[str, float]:
    """Bornes de validité d'une variable numérique brute (vérifiées sur train + test)."""
    if name.startswith("EXT_SOURCE_") or name == "REGION_POPULATION_RELATIVE":
        return {"ge": 0, "le": 1}
    if (
        name.startswith("FLAG_")
        or re.fullmatch(r"(REG|LIVE)_\w+_NOT_\w+", name)
        or re.search(r"_(AVG|MODE|MEDI)$", name)  # caractéristiques du logement normalisées
    ):
        return {"ge": 0, "le": 1}
    if name.startswith(("AMT_", "CNT_")) or name.endswith("_SOCIAL_CIRCLE") or name == "OWN_CAR_AGE":
        return {"ge": 0}
    if name == "DAYS_BIRTH":
        return {"ge": -MAX_AGE_DAYS, "le": 0}
    if name.startswith("DAYS_") and name != "DAYS_EMPLOYED":
        return {"le": 0}  # jours écoulés avant la demande : négatifs
    if name == "HOUR_APPR_PROCESS_START":
        return {"ge": 0, "le": 23}
    return {}


class _CreditApplicationBase(BaseModel):
    # strict : pas de conversion implicite ("123" n'est pas un nombre, 1 n'est pas une modalité)
    model_config = ConfigDict(extra="forbid", strict=True)

    @field_validator("DAYS_EMPLOYED", check_fields=False)
    @classmethod
    def _days_employed(cls, value: float | None) -> float | None:
        if value is not None and value > 0 and value != DAYS_EMPLOYED_ANOMALY:
            raise ValueError(
                f"doit être <= 0 (jours avant la demande) ou {DAYS_EMPLOYED_ANOMALY} "
                "(valeur « sans emploi » des données Home Credit)"
            )
        return value


def build_application_model(schema: FeatureSchema) -> type[BaseModel]:
    """Modèle Pydantic d'une demande brute : toutes les variables sont facultatives."""
    fields: dict[str, Any] = {
        ID_COL: (int | None, Field(None, ge=0, description="Identifiant du client (ignoré par le modèle)")),
    }
    for name in schema.numeric_columns:
        number = Annotated[float, Field(allow_inf_nan=False, **numeric_bounds(name))]
        fields[name] = (number | None, None)
    for name, values in schema.categories.items():
        fields[name] = (str | None, Field(None, description="Modalités connues : " + " | ".join(values)))
    return create_model("CreditApplication", __base__=_CreditApplicationBase, **fields)


FEATURE_SCHEMA = FeatureSchema.from_metadata(
    json.loads((get_settings().model_dir / METADATA_FILE).read_text())
)
CreditApplication = build_application_model(FEATURE_SCHEMA)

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
    traitée comme manquante, comme à l'entraînement. Une variable inconnue, un type
    incorrect ou une valeur hors bornes renvoie une erreur 422.
    """

    model_config = ConfigDict(extra="forbid")

    client_id: int | None = Field(None, ge=0, description="Identifiant optionnel (SK_ID_CURR)")
    features: CreditApplication = Field(  # type: ignore[valid-type]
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


class FeatureDriftResponse(BaseModel):
    feature: str
    kind: Literal["numeric", "categorical"]
    psi: float | None = Field(description="None tant que la fenêtre compte moins de 100 prédictions")
    status: str
    missing_reference: float = Field(description="Part de valeurs manquantes dans la référence")
    missing_current: float | None = Field(description="Part de valeurs manquantes dans la fenêtre récente")


class DriftResponse(BaseModel):
    window: int
    n_current: int = Field(description="Prédictions de la fenêtre (avec variables journalisées)")
    computed_at: str
    score_psi: float | None
    score_status: str
    features: list[FeatureDriftResponse] = Field(description="Triées par PSI décroissant")


class DriftDistributionResponse(BaseModel):
    feature: str
    kind: Literal["numeric", "categorical"]
    labels: list[str] = Field(description="Classes : déciles de la référence ou modalités, puis « manquant »")
    reference: list[float]
    current: list[float] | None
    n_current: int
    psi: float | None
    status: str
