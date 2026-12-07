"""Chemins des artefacts, surchargeables par variables d'environnement."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    model_dir: Path
    clients_path: Path
    reference_path: Path
    predictions_db: Path


def get_settings() -> Settings:
    """Lit la configuration au démarrage de l'API (et non à l'import)."""
    artifacts = Path(os.getenv("ARTIFACTS_DIR", ROOT / "artifacts"))
    return Settings(
        model_dir=Path(os.getenv("MODEL_DIR", artifacts / "model")),
        clients_path=Path(os.getenv("CLIENTS_PATH", artifacts / "clients.parquet")),
        reference_path=Path(os.getenv("REFERENCE_PATH", artifacts / "reference.parquet")),
        predictions_db=Path(os.getenv("PREDICTIONS_DB", ROOT / "logs" / "predictions.db")),
    )
