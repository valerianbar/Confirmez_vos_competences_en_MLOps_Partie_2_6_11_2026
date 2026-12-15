"""Échantillon de démonstration (artifacts/demo/) : embarqué dans l'image Docker déployée (Render)."""

import numpy as np
import pandas as pd

from api.config import DEMO_DIRNAME, ROOT, get_settings
from api.preprocessing import ID_COL, TARGET_COL
from scripts.make_demo_data import KEEP_IDS, N_CLIENTS, N_REFERENCE, make_demo_data

DEMO = ROOT / "artifacts" / DEMO_DIRNAME


def test_repli_sur_l_echantillon_si_la_base_complete_manque(monkeypatch, tmp_path):
    monkeypatch.delenv("CLIENTS_PATH", raising=False)
    monkeypatch.delenv("REFERENCE_PATH", raising=False)
    monkeypatch.setenv("ARTIFACTS_DIR", str(tmp_path))
    (tmp_path / DEMO_DIRNAME).mkdir()
    for name in ("clients.parquet", "reference.parquet"):
        (tmp_path / DEMO_DIRNAME / name).touch()

    settings = get_settings()  # image Docker : seul l'échantillon est présent
    assert settings.clients_path == tmp_path / DEMO_DIRNAME / "clients.parquet"
    assert settings.reference_path == tmp_path / DEMO_DIRNAME / "reference.parquet"

    (tmp_path / "clients.parquet").touch()  # base complète exportée : prioritaire
    assert get_settings().clients_path == tmp_path / "clients.parquet"

    monkeypatch.setenv("CLIENTS_PATH", "/data/clients.parquet")  # docker compose : variable imposée
    assert str(get_settings().clients_path) == "/data/clients.parquet"


def test_echantillon_versionne_coherent_avec_le_modele(model):
    clients = pd.read_parquet(DEMO / "clients.parquet")
    reference = pd.read_parquet(DEMO / "reference.parquet")

    assert len(clients) == N_CLIENTS and clients[ID_COL].is_unique
    assert set(KEEP_IDS) <= set(clients[ID_COL])
    assert set(model.schema.raw_columns) <= set(clients.columns)

    assert len(reference) == N_REFERENCE
    assert {TARGET_COL, "SCORE"} <= set(reference.columns)
    # Le score de la référence doit venir du modèle exporté : sinon, régénérer l'échantillon
    # (scripts/make_demo_data.py, lancé automatiquement par scripts/export_model.py).
    head = reference.head(50)
    assert np.allclose(model.predict_proba(head), head["SCORE"], atol=1e-6)


def test_make_demo_data(tmp_path, data_files):
    for name in ("clients", "reference"):
        (tmp_path / f"{name}.parquet").write_bytes(data_files[name].read_bytes())

    clients, reference = make_demo_data(tmp_path, n_clients=5, n_reference=8)
    assert len(clients) == 5 and set(KEEP_IDS) <= set(clients[ID_COL])
    assert len(reference) == 8 and clients[ID_COL].is_monotonic_increasing
    assert (tmp_path / DEMO_DIRNAME / "clients.parquet").exists()

    again, _ = make_demo_data(tmp_path, n_clients=5, n_reference=8)
    pd.testing.assert_frame_equal(clients, again)  # tirage reproductible
