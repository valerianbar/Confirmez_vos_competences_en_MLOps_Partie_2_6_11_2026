"""Échantillon de démonstration embarqué dans l'image Docker de l'API (déploiement cloud, ex. Render).

La base complète (``artifacts/clients.parquet`` : 48 744 clients, ``artifacts/reference.parquet`` :
20 000 lignes) est exclue de Git : docker compose la monte depuis le disque. Une API déployée depuis
le dépôt n'en dispose donc pas. Cet échantillon, versionné dans ``artifacts/demo/``, la remplace :

- ``artifacts/demo/clients.parquet``   : 2 000 clients tirés au hasard (dont le client 100001 des exemples) ;
- ``artifacts/demo/reference.parquet`` : 5 000 lignes de la référence (TARGET + score du modèle exporté).

Assez pour le dashboard (comparaison, simulation) et la dérive, en restant petit (environ 1 Mo) et
léger en mémoire (offres cloud gratuites limitées à 512 Mo). L'API l'utilise automatiquement quand la
base complète est absente (``api/config.py``).

Le score de la référence dépend du modèle : ``scripts/export_model.py`` régénère l'échantillon à
chaque export. Usage manuel :  uv run python scripts/make_demo_data.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from api.config import DEMO_DIRNAME  # noqa: E402
from api.preprocessing import ID_COL  # noqa: E402

N_CLIENTS = 2_000
N_REFERENCE = 5_000
KEEP_IDS = (100001,)  # client utilisé dans les exemples (doc Swagger, tests, README)
SEED = 0


def make_demo_data(
    artifacts: Path, n_clients: int = N_CLIENTS, n_reference: int = N_REFERENCE, seed: int = SEED
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tire l'échantillon dans la base complète et l'écrit dans ``<artifacts>/demo/``."""
    clients = pd.read_parquet(artifacts / "clients.parquet")
    reference = pd.read_parquet(artifacts / "reference.parquet")

    keep = clients[clients[ID_COL].isin(KEEP_IDS)]
    others = clients.drop(keep.index)
    sample = others.sample(n=min(n_clients, len(clients)) - len(keep), random_state=seed)
    demo_clients = pd.concat([keep, sample]).sort_values(ID_COL).reset_index(drop=True)
    demo_reference = (
        reference.sample(n=min(n_reference, len(reference)), random_state=seed)
        .sort_values(ID_COL)
        .reset_index(drop=True)
    )

    out = artifacts / DEMO_DIRNAME
    out.mkdir(parents=True, exist_ok=True)
    demo_clients.to_parquet(out / "clients.parquet", index=False)
    demo_reference.to_parquet(out / "reference.parquet", index=False)
    return demo_clients, demo_reference


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--artifacts", type=Path, default=ROOT / "artifacts")
    p.add_argument("--clients", type=int, default=N_CLIENTS)
    p.add_argument("--reference", type=int, default=N_REFERENCE)
    args = p.parse_args()
    clients, reference = make_demo_data(args.artifacts, args.clients, args.reference)
    out = args.artifacts / DEMO_DIRNAME
    size_kb = sum(f.stat().st_size for f in out.glob("*.parquet")) / 1024
    print(f"Échantillon de démonstration : {len(clients)} clients, {len(reference)} lignes de référence")
    print(f"  -> {out} ({size_kb:.0f} Ko)")


if __name__ == "__main__":
    main()
