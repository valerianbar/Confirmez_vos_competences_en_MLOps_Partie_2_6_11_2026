"""Chemins des artefacts, surchargeables par variables d'environnement.

Sans variable d'environnement, l'API prend la base complète (``artifacts/clients.parquet`` et
``artifacts/reference.parquet``, produites par ``scripts/export_model.py`` et exclues de Git) et, à
défaut, l'échantillon de démonstration versionné dans ``artifacts/demo/`` : c'est le cas d'une
image Docker déployée depuis le dépôt (Render), qui n'embarque que l'échantillon.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEMO_DIRNAME = "demo"  # artifacts/demo/ : échantillon versionné (scripts/make_demo_data.py)


@dataclass(frozen=True)
class Settings:
    model_dir: Path
    clients_path: Path
    reference_path: Path
    predictions_db: Path


def _data_file(env_var: str, artifacts: Path, filename: str) -> Path:
    """Chemin imposé par `env_var`, sinon la base complète, sinon l'échantillon de démonstration."""
    if os.getenv(env_var):
        return Path(os.environ[env_var])
    full, demo = artifacts / filename, artifacts / DEMO_DIRNAME / filename
    return demo if not full.exists() and demo.exists() else full


def get_settings() -> Settings:
    """Lit la configuration au démarrage de l'API (et non à l'import)."""
    artifacts = Path(os.getenv("ARTIFACTS_DIR", ROOT / "artifacts"))
    return Settings(
        model_dir=Path(os.getenv("MODEL_DIR", artifacts / "model")),
        clients_path=_data_file("CLIENTS_PATH", artifacts, "clients.parquet"),
        reference_path=_data_file("REFERENCE_PATH", artifacts, "reference.parquet"),
        predictions_db=Path(os.getenv("PREDICTIONS_DB", ROOT / "logs" / "predictions.db")),
    )
