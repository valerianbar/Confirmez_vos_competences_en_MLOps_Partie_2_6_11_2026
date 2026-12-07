from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.config import get_settings
from api.main import app
from api.model import ScoringModel

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def model() -> ScoringModel:
    return ScoringModel(get_settings().model_dir)


@pytest.fixture(scope="session")
def clients_raw() -> pd.DataFrame:
    """20 premières demandes de application_test.csv."""
    return pd.read_csv(FIXTURES / "clients_sample.csv")


@pytest.fixture(scope="session")
def data_files(tmp_path_factory, clients_raw, model) -> dict[str, Path]:
    """Base clients + référence miniatures (les vraies sont générées par export_model.py)."""
    folder = tmp_path_factory.mktemp("artifacts")
    clients_path = folder / "clients.parquet"
    clients_raw.to_parquet(clients_path, index=False)

    reference = clients_raw.copy()
    reference.insert(1, "TARGET", np.arange(len(reference)) % 2)
    reference["SCORE"] = model.predict_proba(reference)
    reference_path = folder / "reference.parquet"
    reference.to_parquet(reference_path, index=False)
    return {"clients": clients_path, "reference": reference_path}


@pytest.fixture
def api(monkeypatch, tmp_path, data_files):
    monkeypatch.setenv("CLIENTS_PATH", str(data_files["clients"]))
    monkeypatch.setenv("REFERENCE_PATH", str(data_files["reference"]))
    monkeypatch.setenv("PREDICTIONS_DB", str(tmp_path / "predictions.db"))
    with TestClient(app) as test_client:
        yield test_client
