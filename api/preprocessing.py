"""Préprocessing identique à celui du notebook (cellules 25 à 46).

Une demande de crédit brute (colonnes de ``application_test.csv``) est
transformée en exactement les 242 colonnes attendues par le modèle :

1. ``DAYS_EMPLOYED == 365243`` -> drapeau ``DAYS_EMPLOYED_ANOM`` + valeur manquante ;
2. ``DAYS_BIRTH`` en valeur absolue ;
3. one-hot encoding des variables catégorielles (modalités vues à l'entraînement) ;
4. alignement sur l'ordre des colonnes de la signature MLflow.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from api.timing import timed

ID_COL = "SK_ID_CURR"
TARGET_COL = "TARGET"
DAYS_EMPLOYED_ANOMALY = 365243
ANOM_FLAG_COL = "DAYS_EMPLOYED_ANOM"


@dataclass(frozen=True)
class FeatureSchema:
    """Description des entrées brutes et des features du modèle."""

    feature_columns: list[str]
    numeric_columns: list[str]
    categorical_columns: list[str]
    dummy_columns: dict[str, tuple[str, str]]  # feature one-hot -> (colonne, modalité)

    @classmethod
    def from_metadata(cls, metadata: dict) -> FeatureSchema:
        return cls(
            feature_columns=list(metadata["feature_columns"]),
            numeric_columns=list(metadata["numeric_columns"]),
            categorical_columns=list(metadata["categorical_columns"]),
            dummy_columns={k: (v[0], v[1]) for k, v in metadata["dummy_columns"].items()},
        )

    @property
    def raw_columns(self) -> list[str]:
        return self.numeric_columns + self.categorical_columns

    @property
    def categories(self) -> dict[str, list[str]]:
        """Modalités connues du modèle, par variable catégorielle."""
        cats: dict[str, list[str]] = {c: [] for c in self.categorical_columns}
        for col, value in self.dummy_columns.values():
            cats[col].append(value)
        return {c: sorted(v) for c, v in cats.items()}

    def raw_feature_of(self, feature: str) -> str:
        """Variable brute d'origine d'une feature du modèle (pour regrouper SHAP)."""
        if feature in self.dummy_columns:
            return self.dummy_columns[feature][0]
        if feature == ANOM_FLAG_COL:
            return "DAYS_EMPLOYED"
        return feature


def build_dummy_columns(
    feature_columns: list[str], numeric_columns: list[str], categorical_columns: list[str]
) -> dict[str, tuple[str, str]]:
    """Retrouve (colonne, modalité) pour chaque feature one-hot ``<colonne>_<modalité>``."""
    numeric = set(numeric_columns)
    dummies: dict[str, tuple[str, str]] = {}
    for feature in feature_columns:
        if feature in numeric or feature == ANOM_FLAG_COL:
            continue
        candidates = [c for c in categorical_columns if feature.startswith(f"{c}_")]
        if not candidates:
            raise ValueError(f"Feature inconnue, ni numérique ni one-hot : {feature}")
        col = max(candidates, key=len)
        dummies[feature] = (col, feature[len(col) + 1 :])
    return dummies


@timed
def preprocess(raw: pd.DataFrame, schema: FeatureSchema) -> pd.DataFrame:
    """Transforme des demandes brutes en matrice de features (float) pour le modèle.

    Les colonnes absentes sont traitées comme manquantes (NaN pour les numériques,
    aucune modalité active pour les catégorielles), comme à l'entraînement.
    """
    df = raw.reindex(columns=schema.raw_columns)
    numeric = df[schema.numeric_columns].astype(float)

    anomaly = numeric["DAYS_EMPLOYED"] == DAYS_EMPLOYED_ANOMALY
    numeric["DAYS_EMPLOYED"] = numeric["DAYS_EMPLOYED"].mask(anomaly)
    numeric["DAYS_BIRTH"] = numeric["DAYS_BIRTH"].abs()

    parts = {col: numeric[col] for col in schema.numeric_columns}
    parts[ANOM_FLAG_COL] = anomaly.astype(float)
    for feature, (col, value) in schema.dummy_columns.items():
        parts[feature] = (df[col] == value).astype(float)

    return pd.DataFrame(parts, index=raw.index)[schema.feature_columns]
