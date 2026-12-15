"""Journal des prédictions (SQLite) et indicateurs de suivi en production."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from api.timing import timed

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
    n_missing     INTEGER NOT NULL,
    features      TEXT
)
"""
# Colonnes renvoyées par read() : tout sauf `features` (variables d'entrée, lues par read_window).
_LOG_COLUMNS = "id, timestamp, client_id, source, score, threshold, refused, model_version, latency_ms, n_missing"

PSI_MIN_PREDICTIONS = 100


def psi_from_counts(reference: np.ndarray, current: np.ndarray) -> float:
    """PSI entre deux comptages par classe (référence, production).

    Une classe vide d'un seul côté compte pour une demi-observation : son poids dépend de la
    taille de l'échantillon (un plancher fixe, du type 1e-6, ferait exploser le logarithme dès
    qu'une modalité de 5 % manque dans 150 prédictions). Les classes vides des deux côtés sont ignorées.
    """
    ref, cur = np.asarray(reference, dtype=float), np.asarray(current, dtype=float)
    keep = (ref + cur) > 0
    ref, cur = ref[keep], cur[keep]
    ref_share = np.maximum(ref, 0.5) / ref.sum()
    cur_share = np.maximum(cur, 0.5) / cur.sum()
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def population_stability_index(reference: np.ndarray, current: np.ndarray, n_bins: int = 10) -> float:
    """PSI entre deux distributions de scores (déciles de la référence).

    Lecture usuelle : < 0.1 stable · 0.1 - 0.25 dérive modérée · > 0.25 dérive forte.
    """
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, n_bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    return psi_from_counts(np.histogram(reference, edges)[0], np.histogram(current, edges)[0])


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
            # Migration des journaux créés avant le suivi des variables d'entrée.
            columns = {row[1] for row in conn.execute("PRAGMA table_info(predictions)")}
            if "features" not in columns:
                conn.execute("ALTER TABLE predictions ADD COLUMN features TEXT")

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    @timed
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
        features: dict[str, float | str | None] | None = None,
    ) -> None:
        """`features` : variables d'entrée suivies pour la dérive (et seulement elles)."""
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
            None if features is None else json.dumps(features, ensure_ascii=False),
        )
        with closing(self._connect()) as conn, conn:
            conn.execute(
                "INSERT INTO predictions (timestamp, client_id, source, score, threshold, refused,"
                " model_version, latency_ms, n_missing, features) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                row,
            )

    @timed
    def read(self, limit: int | None = None) -> pd.DataFrame:
        query = f"SELECT {_LOG_COLUMNS} FROM predictions ORDER BY id DESC"
        params: tuple = ()
        if limit is not None:
            query += " LIMIT ?"
            params = (limit,)
        with closing(self._connect()) as conn:
            logs = pd.read_sql_query(query, conn, params=params)
        logs["client_id"] = logs["client_id"].astype("Int64")  # entier nullable
        return logs

    @timed
    def read_window(self, limit: int) -> tuple[np.ndarray, pd.DataFrame]:
        """Scores et variables d'entrée des `limit` dernières prédictions qui les ont journalisées."""
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT score, features FROM predictions WHERE features IS NOT NULL ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        scores = np.array([score for score, _ in rows], dtype=float)
        features = pd.DataFrame([json.loads(payload) for _, payload in rows])
        return scores, features

    def clear(self) -> int:
        with closing(self._connect()) as conn, conn:
            return conn.execute("DELETE FROM predictions").rowcount

    @timed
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
