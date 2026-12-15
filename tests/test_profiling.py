"""Script de profilage cProfile : il doit voir toutes les étapes d'une prédiction."""

from scripts.profile_inference import function_table, profile


def test_profilage_des_fonctions_du_projet(model, clients_raw):
    stats, timing = profile(model, clients_raw, n=5, explain=True)
    assert timing["sans_profileur_ms"] > 0 and timing["avec_profileur_ms"] > 0

    project = function_table(stats, n=5, project_only=True)
    names = " ".join(project["fonction"])
    for function in ("_score_and_log", "_payload_frame", "predict_proba", "_catboost_predict",
                     "preprocess", "explain", "log"):
        assert function in names, function
    assert "timing.py" not in names  # l'enveloppe @timed est exclue du tableau
    assert (project["cumulé_ms"] >= project["propre_ms"]).all()

    everything = function_table(stats, n=5)
    assert len(everything) > len(project)  # pandas, CatBoost, Pydantic… aussi profilés
