"""Dérive des variables d'entrée : PSI entre la référence d'entraînement et les dernières prédictions.

Pour chaque variable suivie, les classes sont apprises sur la référence :
- numérique (plus de 10 valeurs distinctes) : déciles de la référence ;
- catégorielle ou numérique discrète (drapeaux 0/1…) : une classe par modalité fréquente, plus
  « autre » pour les modalités rares ou jamais vues à l'entraînement.
Une classe « manquant » s'y ajoute toujours : une hausse des valeurs manquantes est une dérive.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from api.monitoring import (
    PSI_MIN_PREDICTIONS,
    PredictionLogger,
    population_stability_index,
    psi_from_counts,
    psi_status,
)
from api.timing import timed

DRIFT_WINDOW = 500  # prédictions récentes comparées à la référence
DRIFT_TOP_FEATURES = 20  # variables suivies : les plus importantes pour le modèle
N_BINS = 10
MIN_CATEGORY_SHARE = 0.02  # modalité suivie seule si elle pèse au moins 2 % de la référence
OTHER, MISSING = "autre", "manquant"


def _format_edge(value: float) -> str:
    return f"{value:,.0f}".replace(",", " ") if abs(value) >= 1000 else f"{value:.3g}"


@dataclass(frozen=True)
class Bins:
    """Découpage d'une variable, appris sur la référence."""

    kind: str  # "numeric" | "categorical"
    edges: np.ndarray = field(default_factory=lambda: np.empty(0))  # bornes intérieures (numeric)
    categories: tuple[str, ...] = ()  # modalités de la référence (categorical)
    numeric_values: bool = False  # modalités numériques (drapeaux 0/1, compteurs…)

    @classmethod
    def fit(cls, reference: pd.Series, n_bins: int = N_BINS) -> Bins:
        values = reference.dropna()
        numeric = pd.api.types.is_numeric_dtype(reference)
        if numeric and values.nunique() > n_bins:
            quantiles = np.quantile(values.astype(float), np.linspace(0, 1, n_bins + 1))
            return cls("numeric", edges=np.unique(quantiles)[1:-1])
        # Modalités rares regroupées dans « autre » : avec quelques centaines de prédictions,
        # des dizaines de petites classes vides par hasard gonfleraient artificiellement le PSI.
        shares = cls._keys(values, numeric).value_counts(normalize=True)
        categories = shares[shares >= MIN_CATEGORY_SHARE].index
        return cls("categorical", categories=tuple(categories), numeric_values=numeric)

    @staticmethod
    def _keys(values: pd.Series, numeric: bool) -> pd.Series:
        if numeric:
            return pd.to_numeric(values, errors="coerce").map(lambda v: f"{v:g}")
        return values.astype(str)

    @property
    def labels(self) -> list[str]:
        if self.kind == "numeric":
            e = [_format_edge(v) for v in self.edges]
            if not e:
                return ["toutes valeurs", MISSING]
            middle = [f"{a} – {b}" for a, b in zip(e[:-1], e[1:])]
            return [f"< {e[0]}", *middle, f"≥ {e[-1]}", MISSING]
        return [*self.categories, OTHER, MISSING]

    def counts(self, series: pd.Series) -> np.ndarray:
        """Effectif de chaque classe (dernière classe : valeurs manquantes)."""
        if self.kind == "numeric":
            values = pd.to_numeric(series, errors="coerce")
            missing = values.isna()
            codes = np.searchsorted(self.edges, values[~missing].to_numpy(float), side="right")
            n_classes = len(self.edges) + 1
        else:
            missing = series.isna()
            index = {category: i for i, category in enumerate(self.categories)}
            keys = self._keys(series[~missing], self.numeric_values)
            codes = keys.map(index).fillna(len(self.categories)).to_numpy(int)  # inconnue -> « autre »
            n_classes = len(self.categories) + 1
        return np.append(np.bincount(codes, minlength=n_classes), int(missing.sum()))

    def shares(self, series: pd.Series) -> np.ndarray:
        """Part de chaque classe (dernière classe : valeurs manquantes)."""
        return self.counts(series) / max(len(series), 1)


@dataclass(frozen=True)
class FeatureDrift:
    feature: str
    kind: str
    psi: float | None
    status: str
    missing_reference: float
    missing_current: float | None


@dataclass(frozen=True)
class DriftReport:
    window: int
    n_current: int
    computed_at: str
    score_psi: float | None
    score_status: str
    features: list[FeatureDrift]  # triées par PSI décroissant


class DriftMonitor:
    """Compare la distribution des variables suivies : référence vs fenêtre des dernières prédictions."""

    def __init__(
        self,
        reference: pd.DataFrame,
        features: list[str],
        logger: PredictionLogger,
        window: int = DRIFT_WINDOW,
        cache_seconds: float = 10.0,
    ):
        self.features = [f for f in features if f in reference.columns]
        self.logger = logger
        self.window = window
        self.bins = {f: Bins.fit(reference[f]) for f in self.features}
        self._reference_counts = {f: self.bins[f].counts(reference[f]) for f in self.features}
        self._reference_scores = reference["SCORE"].to_numpy(float) if "SCORE" in reference else None
        self._cache_seconds = cache_seconds
        self._cache: tuple[float, DriftReport] | None = None
        self._lock = threading.Lock()

    def _current(self, window: int | None) -> tuple[np.ndarray, pd.DataFrame]:
        scores, current = self.logger.read_window(window or self.window)
        return scores, current.reindex(columns=self.features)

    @timed
    def report(self, window: int | None = None) -> DriftReport:
        scores, current = self._current(window)
        n = len(current)
        enough = n >= PSI_MIN_PREDICTIONS
        features = []
        for name in self.features:
            reference_counts = self._reference_counts[name]
            current_counts = self.bins[name].counts(current[name])
            psi = psi_from_counts(reference_counts, current_counts) if enough else None
            features.append(
                FeatureDrift(
                    feature=name,
                    kind=self.bins[name].kind,
                    psi=psi,
                    status=psi_status(psi),
                    missing_reference=float(reference_counts[-1] / reference_counts.sum()),
                    missing_current=float(current_counts[-1] / n) if n else None,
                )
            )
        features.sort(key=lambda f: -1 if f.psi is None else f.psi, reverse=True)
        score_psi = (
            population_stability_index(self._reference_scores, scores)
            if enough and self._reference_scores is not None
            else None
        )
        return DriftReport(
            window=window or self.window,
            n_current=n,
            computed_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            score_psi=score_psi,
            score_status=psi_status(score_psi),
            features=features,
        )

    def cached_report(self) -> DriftReport:
        """Rapport recalculé au plus toutes les `cache_seconds` (lu par les métriques OpenTelemetry)."""
        with self._lock:
            now = time.monotonic()
            if self._cache is None or now - self._cache[0] > self._cache_seconds:
                self._cache = (now, self.report())
            return self._cache[1]

    @timed
    def distribution(self, feature: str, window: int | None = None) -> dict:
        """Répartition d'une variable suivie par classe : référence vs fenêtre récente."""
        _, current = self._current(window)
        n = len(current)
        bins = self.bins[feature]
        reference_counts = self._reference_counts[feature]
        current_counts = bins.counts(current[feature])
        psi = psi_from_counts(reference_counts, current_counts) if n >= PSI_MIN_PREDICTIONS else None
        return {
            "feature": feature,
            "kind": bins.kind,
            "labels": bins.labels,
            "reference": (reference_counts / reference_counts.sum()).tolist(),
            "current": (current_counts / n).tolist() if n else None,
            "n_current": n,
            "psi": psi,
            "status": psi_status(psi),
        }
