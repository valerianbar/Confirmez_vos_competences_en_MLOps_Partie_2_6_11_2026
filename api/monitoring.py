"""Journal des prédictions (SQLite) et indicateurs de suivi en production."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

_SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp     TEXT    NOT NULL,
    client_id     INTEGER,
    source        TEXT    NOT NULL,
    score         REAL    NOT NULL,
    threshold     REAL    NOT NULL,
    refused       INTEGER NOT NULL,
    model_version TEXT    NOT NULL,
    latency_ms    REAL    NOT NULL,
    n_missing     INTEGER NOT NULL
)
"""

PSI_MIN_PREDICTIONS = 100


def population_stability_index(reference: np.ndarray, current: np.ndarray, n_bins: int = 10) -> float:
    """PSI entre deux distributions de scores (déciles de la référence).

    Lecture usuelle : < 0.1 stable · 0.1 - 0.25 dérive modérée · > 0.25 dérive forte.
    """
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, n_bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    ref = np.histogram(reference, edges)[0] / len(reference)
    cur = np.histogram(current, edges)[0] / len(current)
    ref, cur = np.clip(ref, 1e-6, None), np.clip(cur, 1e-6, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def psi_status(psi: float | None) -> str:
    if psi is None:
        return "insuffisant"
    if psi < 0.1:
        return "stable"
    if psi < 0.25:
        return "dérive modérée"
    return "dérive forte"


class PredictionLogger:
    """Enregistre chaque prédiction servie par l'API (une connexion par appel : thread-safe)."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn, conn:
            conn.execute(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def log(
        self,
        *,
        client_id: int | None,
        source: str,
        score: float,
        threshold: float,
        refused: bool,
        model_version: str,
        latency_ms: float,
        n_missing: int,
    ) -> None:
        row = (
            datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            client_id,
            source,
            score,
            threshold,
            int(refused),
            model_version,
            latency_ms,
            n_missing,
        )
        with closing(self._connect()) as conn, conn:
            conn.execute(
                "INSERT INTO predictions (timestamp, client_id, source, score, threshold, refused,"
                " model_version, latency_ms, n_missing) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                row,
            )

    def read(self, limit: int | None = None) -> pd.DataFrame:
        query = "SELECT * FROM predictions ORDER BY id DESC"
        params: tuple = ()
        if limit is not None:
            query += " LIMIT ?"
            params = (limit,)
        with closing(self._connect()) as conn:
            logs = pd.read_sql_query(query, conn, params=params)
        logs["client_id"] = logs["client_id"].astype("Int64")  # entier nullable
        return logs

    def clear(self) -> int:
        with closing(self._connect()) as conn, conn:
            return conn.execute("DELETE FROM predictions").rowcount

    def summary(self, reference_scores: np.ndarray | None, n_bins: int = 20) -> dict:
        logs = self.read()
        edges = np.linspace(0, 1, n_bins + 1)
        reference_hist = (
            (np.histogram(reference_scores, edges)[0] / len(reference_scores)).tolist()
            if reference_scores is not None
            else None
        )
        if logs.empty:
            return {
                "n_predictions": 0,
                "refusal_rate": None,
                "mean_score": None,
                "latency_ms": None,
                "psi": None,
                "psi_status": psi_status(None),
                "by_source": {},
                "by_model_version": {},
                "score_histogram": {"edges": edges.tolist(), "current": None, "reference": reference_hist},
            }

        scores = logs["score"].to_numpy()
        psi = None
        if reference_scores is not None and len(scores) >= PSI_MIN_PREDICTIONS:
            psi = population_stability_index(reference_scores, scores)
        latency = logs["latency_ms"]
        return {
            "n_predictions": int(len(logs)),
            "refusal_rate": float(logs["refused"].mean()),
            "mean_score": float(scores.mean()),
            "latency_ms": {
                "mean": float(latency.mean()),
                "p50": float(latency.quantile(0.5)),
                "p95": float(latency.quantile(0.95)),
                "max": float(latency.max()),
            },
            "psi": psi,
            "psi_status": psi_status(psi),
            "by_source": logs["source"].value_counts().to_dict(),
            "by_model_version": logs["model_version"].value_counts().to_dict(),
            "score_histogram": {
                "edges": edges.tolist(),
                "current": (np.histogram(scores, edges)[0] / len(scores)).tolist(),
                "reference": reference_hist,
            },
        }
