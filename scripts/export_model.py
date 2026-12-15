"""Exporte le modèle « champion » du Model Registry MLflow vers ``artifacts/``.

Produit tout ce dont l'API a besoin, sans dépendre de MLflow au runtime :

- ``artifacts/model/model.cbm``      : le modèle CatBoost ;
- ``artifacts/model/metadata.json``  : version, seuil métier, métriques, schéma des features ;
- ``artifacts/clients.parquet``      : demandes brutes de ``application_test.csv`` (clients à scorer) ;
- ``artifacts/reference.parquet``    : échantillon d'entraînement + TARGET + score
                                       (comparaison client / population et référence de dérive) ;
- ``artifacts/demo/``                 : petit échantillon des deux, versionné et embarqué dans
                                       l'image Docker (déploiement cloud) : scripts/make_demo_data.py.

Usage :  uv run python scripts/export_model.py
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from api.model import METADATA_FILE, MODEL_FILE, ScoringModel  # noqa: E402
from api.preprocessing import (  # noqa: E402
    ANOM_FLAG_COL,
    ID_COL,
    TARGET_COL,
    build_dummy_columns,
)
from scripts.make_demo_data import make_demo_data  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tracking-uri", default=f"sqlite:///{ROOT / 'mlflow.db'}")
    p.add_argument("--model-name", default="home_credit_default_cat")
    p.add_argument("--alias", default="champion")
    p.add_argument("--data-dir", type=Path, default=ROOT / "input")
    p.add_argument("--out-dir", type=Path, default=ROOT / "artifacts")
    p.add_argument("--reference-size", type=int, default=20_000)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    model_dir = args.out_dir / "model"
    model_dir.mkdir(parents=True, exist_ok=True)

    # 1) Version « champion » du registry + run source (seuil, métriques, hyperparamètres)
    mlflow.set_tracking_uri(args.tracking_uri)
    client = MlflowClient()
    mv = client.get_model_version_by_alias(args.model_name, args.alias)
    uri = f"models:/{args.model_name}@{args.alias}"
    feature_columns = mlflow.models.get_model_info(uri).signature.inputs.input_names()

    with tempfile.TemporaryDirectory() as tmp:
        local = Path(mlflow.artifacts.download_artifacts(uri, dst_path=tmp))
        shutil.copy(local / "model.cb", model_dir / MODEL_FILE)

    source_run_id = mv.tags.get("source_run_id")
    source_run = client.get_run(source_run_id) if source_run_id else None
    metrics = dict(source_run.data.metrics) if source_run else {}
    params = dict(source_run.data.params) if source_run else {}

    # 2) Schéma des entrées brutes (colonnes de application_test.csv)
    train = pd.read_csv(args.data_dir / "application_train.csv")
    test = pd.read_csv(args.data_dir / "application_test.csv")
    raw_cols = [c for c in test.columns if c != ID_COL]
    categorical = [c for c in raw_cols if not pd.api.types.is_numeric_dtype(test[c])]
    numeric = [c for c in raw_cols if c not in categorical]
    dummies = build_dummy_columns(feature_columns, numeric, categorical)

    expected = set(numeric) | {ANOM_FLAG_COL} | set(dummies)
    if expected != set(feature_columns):
        raise RuntimeError(f"Schéma incohérent : {sorted(expected ^ set(feature_columns))}")

    metadata = {
        "model_name": args.model_name,
        "model_version": mv.version,
        "alias": args.alias,
        "registry_run_id": mv.run_id,
        "source_run_id": source_run_id,
        "threshold": float(mv.tags["threshold_cost"]),
        "metrics": metrics,
        "params": params,
        "feature_columns": feature_columns,
        "numeric_columns": numeric,
        "categorical_columns": categorical,
        "dummy_columns": dummies,
        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (model_dir / METADATA_FILE).write_text(json.dumps(metadata, indent=2, ensure_ascii=False))

    # 3) Clients à scorer + échantillon de référence scoré
    test.to_parquet(args.out_dir / "clients.parquet", index=False)

    model = ScoringModel(model_dir)
    reference = train.sample(n=min(args.reference_size, len(train)), random_state=50)
    reference = reference[[ID_COL, TARGET_COL, *raw_cols]].copy()
    reference["SCORE"] = model.predict_proba(reference)
    reference.to_parquet(args.out_dir / "reference.parquet", index=False)

    print(f"Modèle {args.model_name} v{mv.version} (@{args.alias}) exporté vers {model_dir}")
    print(f"  seuil métier = {metadata['threshold']} | {len(feature_columns)} features")
    print(f"  clients : {len(test)} | référence : {len(reference)} lignes")

    # 4) Échantillon de démonstration (versionné) : son score doit suivre le modèle exporté
    demo_clients, demo_reference = make_demo_data(args.out_dir)
    print(f"  démonstration : {len(demo_clients)} clients | {len(demo_reference)} lignes -> {args.out_dir / 'demo'}")


if __name__ == "__main__":
    main()
