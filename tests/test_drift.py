"""Dérive des variables d'entrée : PSI par comptages, classes apprises sur la référence, moniteur."""

import sqlite3
from contextlib import closing

import numpy as np
import pandas as pd
import pytest

from api.drift import MISSING, OTHER, Bins, DriftMonitor
from api.monitoring import PredictionLogger, psi_from_counts


def test_psi_par_comptages():
    reference = np.array([900, 100])
    assert psi_from_counts(reference, reference) == pytest.approx(0)
    # Modalité de 10 % absente de 150 prédictions : dérive forte, mais PSI fini et raisonnable
    # (plancher d'une demi-observation, et non 1e-6 qui le ferait exploser).
    assert 0.25 < psi_from_counts(reference, np.array([150, 0])) < 1
    # Classes vides des deux côtés ignorées.
    assert psi_from_counts([900, 100, 0], [90, 10, 0]) == pytest.approx(0)


def test_classes_numeriques_deciles_de_la_reference():
    reference = pd.Series(np.random.default_rng(0).normal(size=10_000))
    bins = Bins.fit(reference)
    assert bins.kind == "numeric"
    shares = bins.shares(reference)
    assert len(shares) == len(bins.labels) == 11  # 10 déciles + manquant
    assert shares[:-1] == pytest.approx(np.full(10, 0.1), abs=0.01)
    assert bins.labels[-1] == MISSING


def test_classes_categorielles_modalites_rares_et_inconnues():
    reference = pd.Series(["A"] * 600 + ["B"] * 390 + ["C"] * 10)  # C : 1 % -> regroupée dans « autre »
    bins = Bins.fit(reference)
    assert bins.kind == "categorical"
    assert bins.labels == ["A", "B", OTHER, MISSING]
    # Z (jamais vue) et C (rare) -> autre ; None -> manquant
    assert bins.shares(pd.Series(["A", "Z", None, "C"])).tolist() == [0.25, 0, 0.5, 0.25]


def test_drapeau_numerique_traite_en_modalites():
    bins = Bins.fit(pd.Series([0.0] * 700 + [1.0] * 300))
    assert bins.kind == "categorical"
    assert bins.labels[:2] == ["0", "1"]
    # 1 (entier JSON) et 1.0 tombent dans la même classe
    assert bins.shares(pd.Series([1, 1.0, 0])).tolist()[:2] == pytest.approx([1 / 3, 2 / 3])


def test_moniteur_stable_puis_derive(tmp_path, drift_reference, log_predictions):
    logger = PredictionLogger(tmp_path / "predictions.db")
    monitor = DriftMonitor(drift_reference, ["x", "c", "absente"], logger, window=300)
    assert monitor.features == ["x", "c"]  # variable absente de la référence ignorée

    empty = monitor.report()
    assert empty.n_current == 0
    assert all(f.psi is None and f.status == "insuffisant" for f in empty.features)

    rng = np.random.default_rng(1)
    log_predictions(logger, rng.normal(size=300), rng.choice(["a", "b"], 300, p=[0.7, 0.3]), rng.beta(2, 5, 300))
    stable = monitor.report()
    assert {f.feature: f.status for f in stable.features} == {"x": "stable", "c": "stable"}
    assert stable.score_status == "stable"

    # 300 nouvelles prédictions (toute la fenêtre) : x décalé d'un écart-type, scores plus élevés.
    log_predictions(logger, rng.normal(1, 1, 300), rng.choice(["a", "b"], 300, p=[0.7, 0.3]), rng.beta(5, 2, 300))
    drifted = monitor.report()
    assert drifted.n_current == 300
    assert drifted.features[0].feature == "x"  # triées par PSI décroissant
    assert drifted.features[0].status == "dérive forte"
    assert {f.feature: f.status for f in drifted.features}["c"] == "stable"
    assert drifted.score_status == "dérive forte"

    distribution = monitor.distribution("x")
    assert len(distribution["labels"]) == len(distribution["reference"]) == len(distribution["current"])
    assert sum(distribution["current"]) == pytest.approx(1)
    assert distribution["psi"] == pytest.approx(drifted.features[0].psi)


def test_hausse_des_valeurs_manquantes_detectee(tmp_path, drift_reference, log_predictions):
    logger = PredictionLogger(tmp_path / "predictions.db")
    monitor = DriftMonitor(drift_reference, ["x"], logger)
    log_predictions(logger, [None] * 150, ["a"] * 150, [0.2] * 150)
    [x] = monitor.report().features
    assert x.missing_reference == 0 and x.missing_current == 1
    assert x.status == "dérive forte"


def test_rapport_en_cache_pour_les_metriques(tmp_path, drift_reference, log_predictions):
    logger = PredictionLogger(tmp_path / "predictions.db")
    monitor = DriftMonitor(drift_reference, ["x"], logger, cache_seconds=3600)
    first = monitor.cached_report()
    log_predictions(logger, [0.0] * 150, ["a"] * 150, [0.2] * 150)
    assert monitor.cached_report() is first  # recalculé au plus toutes les cache_seconds
    assert monitor.report().n_current == 150  # report() est toujours à jour


def test_migration_d_un_journal_existant(tmp_path):
    """Un journal créé avant le suivi des variables reçoit la colonne `features`."""
    path = tmp_path / "ancien.db"
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(
            "CREATE TABLE predictions (id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT NOT NULL,"
            " client_id INTEGER, source TEXT NOT NULL, score REAL NOT NULL, threshold REAL NOT NULL,"
            " refused INTEGER NOT NULL, model_version TEXT NOT NULL, latency_ms REAL NOT NULL,"
            " n_missing INTEGER NOT NULL)"
        )
        conn.execute(
            "INSERT INTO predictions (timestamp, source, score, threshold, refused, model_version,"
            " latency_ms, n_missing) VALUES ('2026-01-01T00:00:00', 'ancien', 0.3, 0.5, 0, '1', 2.0, 0)"
        )

    logger = PredictionLogger(path)
    logger.log(client_id=1, source="test", score=0.4, threshold=0.5, refused=False, model_version="2",
               latency_ms=1.0, n_missing=0, features={"x": 1.5, "c": "a"})
    logs = logger.read()
    assert len(logs) == 2 and "features" not in logs.columns
    scores, features = logger.read_window(10)  # seules les prédictions avec variables journalisées
    assert scores.tolist() == [0.4]
    assert features.to_dict(orient="records") == [{"x": 1.5, "c": "a"}]
