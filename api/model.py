"""Chargement du modèle exporté, prédiction et explication (SHAP natif CatBoost)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

from api.preprocessing import FeatureSchema, preprocess
from api.timing import timed

MODEL_FILE = "model.cbm"
METADATA_FILE = "metadata.json"


@dataclass(frozen=True)
class Explanation:
    base_value: float  # log-odds moyen du modèle
    contributions: pd.Series  # contribution SHAP (log-odds) par variable brute, triée par |valeur|


class ScoringModel:
    """Modèle « champion » + seuil métier, chargés depuis ``artifacts/model``."""

    def __init__(self, model_dir: Path):
        model_dir = Path(model_dir)
        self.metadata: dict = json.loads((model_dir / METADATA_FILE).read_text())
        self.schema = FeatureSchema.from_metadata(self.metadata)
        self.threshold = float(self.metadata["threshold"])
        self.model = CatBoostClassifier()
        self.model.load_model(str(model_dir / MODEL_FILE))
        self._raw_of = {f: self.schema.raw_feature_of(f) for f in self.schema.feature_columns}

    @property
    def name(self) -> str:
        return self.metadata["model_name"]

    @property
    def version(self) -> str:
        return str(self.metadata["model_version"])

    @timed
    def predict_proba(self, raw: pd.DataFrame) -> np.ndarray:
        """Probabilité estimée de défaut (classe 1) pour chaque demande brute."""
        features = preprocess(raw, self.schema)
        return self._catboost_predict(features)

    @timed
    def _catboost_predict(self, features: pd.DataFrame) -> np.ndarray:
        """Inférence CatBoost seule (mesurée à part du préprocessing)."""
        return self.model.predict_proba(features)[:, 1]

    def is_refused(self, score: float) -> bool:
        return score >= self.threshold

    @timed
    def explain(self, raw: pd.DataFrame) -> Explanation:
        """Valeurs SHAP de la première ligne, regroupées par variable brute
        (les colonnes one-hot d'une même variable catégorielle sont sommées)."""
        features = preprocess(raw.iloc[[0]], self.schema)
        shap = self.model.get_feature_importance(Pool(features), type="ShapValues")[0]
        per_feature = pd.Series(shap[:-1], index=self.schema.feature_columns)
        grouped = per_feature.groupby(self._raw_of).sum()
        ordered = grouped.reindex(grouped.abs().sort_values(ascending=False).index)
        return Explanation(base_value=float(shap[-1]), contributions=ordered)

    @timed
    def global_importance(self) -> pd.Series:
        """Importance globale (PredictionValuesChange), regroupée par variable brute."""
        importance = pd.Series(
            self.model.get_feature_importance(), index=self.schema.feature_columns
        )
        return importance.groupby(self._raw_of).sum().sort_values(ascending=False)
