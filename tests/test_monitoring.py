import numpy as np

from api.monitoring import PredictionLogger, population_stability_index, psi_status


def test_psi_distribution_identique_proche_de_zero():
    rng = np.random.default_rng(0)
    reference = rng.beta(2, 3, 20_000)
    assert population_stability_index(reference, rng.beta(2, 3, 5_000)) < 0.02


def test_psi_detecte_un_decalage():
    rng = np.random.default_rng(0)
    reference = rng.beta(2, 3, 20_000)
    psi = population_stability_index(reference, np.clip(reference[:5_000] + 0.25, 0, 1))
    assert psi > 0.25
    assert psi_status(psi) == "dérive forte"


def test_psi_status_seuils():
    assert psi_status(None) == "insuffisant"
    assert psi_status(0.05) == "stable"
    assert psi_status(0.15) == "dérive modérée"


def _log(logger: PredictionLogger, score: float, refused: bool, client_id=None):
    logger.log(client_id=client_id, source="test", score=score, threshold=0.52, refused=refused,
               model_version="1", latency_ms=5.0, n_missing=0)


def test_journal_et_resume(tmp_path):
    logger = PredictionLogger(tmp_path / "logs" / "predictions.db")
    assert logger.summary(None)["n_predictions"] == 0

    _log(logger, 0.30, False, client_id=100001)
    _log(logger, 0.70, True)
    logs = logger.read()
    assert len(logs) == 2
    assert logs["client_id"].iloc[1] == 100001 and logs["client_id"].isna().iloc[0]  # plus récent d'abord

    summary = logger.summary(reference_scores=np.linspace(0, 1, 1000))
    assert summary["n_predictions"] == 2
    assert summary["refusal_rate"] == 0.5
    assert summary["psi"] is None  # moins de 100 prédictions
    assert abs(sum(summary["score_histogram"]["current"]) - 1) < 1e-9

    assert logger.clear() == 2
    assert logger.read().empty
