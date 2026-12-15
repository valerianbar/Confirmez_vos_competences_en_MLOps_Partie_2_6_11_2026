"""Profilage (cProfile) d'une prédiction : temps d'exécution de chaque fonction Python.

Reproduit, sans couche HTTP, le chemin de ``POST /predict`` pour de vrais clients, avec les
fonctions mêmes de l'API : validation Pydantic -> DataFrame -> préprocessing -> CatBoost ->
journal SQLite (et explication SHAP avec ``--explain``).

Usage :
    uv run python scripts/profile_inference.py                       # 300 prédictions
    uv run python scripts/profile_inference.py --n 1000 --explain --top 30
    uvx snakeviz logs/profile_inference.prof                          # vue graphique interactive

Deux tableaux : les fonctions du projet (api/), puis toutes les fonctions (pandas, CatBoost,
Pydantic…) classées par temps propre, c'est-à-dire là où le processeur passe réellement son temps.
cProfile ralentit chaque appel : les durées sont surestimées, mais leur répartition est fiable. Le
script affiche aussi le temps moyen d'une prédiction sans profileur.

En production, le temps des fonctions du projet est mesuré en continu par le décorateur @timed
(api/timing.py) et publié via OpenTelemetry (métrique scoring_function_duration_milliseconds).
"""

from __future__ import annotations

import argparse
import cProfile
import pstats
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from api.config import get_settings  # noqa: E402
from api.drift import DRIFT_TOP_FEATURES  # noqa: E402
from api.main import _explain, _payload_frame, _score_and_log  # noqa: E402
from api.model import ScoringModel  # noqa: E402
from api.monitoring import PredictionLogger  # noqa: E402
from api.preprocessing import ID_COL  # noqa: E402
from api.schemas import PredictRequest  # noqa: E402
from api.telemetry import ScoringTelemetry, build_meter_provider  # noqa: E402

PROJECT_DIR = str(ROOT / "api")
EXCLUDED = (str(ROOT / "api" / "timing.py"),)  # enveloppe de mesure @timed, pas du code métier
DEFAULT_OUTPUT = ROOT / "logs" / "profile_inference.prof"


def load_payloads(clients: pd.DataFrame, n: int, seed: int = 0) -> list[dict]:
    """Corps JSON de n demandes réelles (valeurs manquantes omises, comme un client de l'API)."""
    rows = clients.sample(n, replace=n > len(clients), random_state=seed)
    return [
        {
            key: value if isinstance(value, str) else float(value)
            for key, value in row.items()
            if key != ID_COL and pd.notna(value)
        }
        for _, row in rows.iterrows()
    ]


def fake_request(model: ScoringModel, logger: PredictionLogger) -> SimpleNamespace:
    """Objet qui imite `request.app.state` de FastAPI, pour appeler les fonctions de l'API."""
    state = SimpleNamespace(
        model=model,
        logger=logger,
        monitored_features=list(model.global_importance().index[:DRIFT_TOP_FEATURES]),
        telemetry=ScoringTelemetry(build_meter_provider()),
    )
    return SimpleNamespace(app=SimpleNamespace(state=state))


def run(request: SimpleNamespace, payloads: list[dict], explain: bool) -> None:
    """Ce que fait POST /predict (et POST /explain), pour chaque demande."""
    model = request.app.state.model
    for payload in payloads:
        body = PredictRequest.model_validate({"features": payload})  # validation Pydantic
        frame, warnings = _payload_frame(model, body.features)
        _score_and_log(request, frame, None, "profiling", warnings)
        if explain:
            _explain(request, frame, None, top=10)


def profile(model: ScoringModel, clients: pd.DataFrame, n: int, explain: bool) -> tuple[pstats.Stats, dict]:
    """Profile n prédictions ; renvoie les statistiques cProfile et les temps moyens (ms)."""
    payloads = load_payloads(clients, n)
    with tempfile.TemporaryDirectory() as folder:
        request = fake_request(model, PredictionLogger(Path(folder) / "predictions.db"))
        run(request, payloads[: min(5, n)], explain)  # chauffe : premiers appels plus lents

        start = time.perf_counter()
        run(request, payloads, explain)
        plain_ms = (time.perf_counter() - start) * 1000 / n

        profiler = cProfile.Profile()
        start = time.perf_counter()
        profiler.enable()
        run(request, payloads, explain)
        profiler.disable()
        profiled_ms = (time.perf_counter() - start) * 1000 / n
    return pstats.Stats(profiler), {"sans_profileur_ms": plain_ms, "avec_profileur_ms": profiled_ms}


def _label(filename: str, line: int, name: str) -> str:
    if filename == "~":  # fonction native (C) : nom déjà explicite
        return name
    path = Path(filename)
    if str(path).startswith(str(ROOT)) and "site-packages" not in path.parts:
        where = path.relative_to(ROOT)
    elif "site-packages" in path.parts:
        where = Path(*path.parts[path.parts.index("site-packages") + 1 :])
    else:
        where = Path(path.name)
    return f"{name}  ({where}:{line})"


def function_table(stats: pstats.Stats, n: int, project_only: bool = False) -> pd.DataFrame:
    """Une ligne par fonction : appels, temps propre et cumulé (total et par prédiction)."""
    total = stats.total_tt  # type: ignore[attr-defined]
    rows = []
    for (filename, line, name), (_, ncalls, tottime, cumtime, _) in stats.stats.items():  # type: ignore[attr-defined]
        if project_only and (not filename.startswith(PROJECT_DIR) or filename in EXCLUDED):
            continue
        rows.append(
            {
                "fonction": _label(filename, line, name),
                "appels": ncalls,
                "propre_ms": tottime * 1000,
                "cumulé_ms": cumtime * 1000,
                "cumulé_ms_par_prédiction": cumtime * 1000 / n,
                "part_du_temps_%": 100 * cumtime / total if total else 0.0,
            }
        )
    return pd.DataFrame(rows)


def _print_table(title: str, table: pd.DataFrame, sort: str, top: int) -> None:
    print(f"\n{title}\n" + "-" * len(title))
    shown = table.sort_values(sort, ascending=False).head(top)
    print(shown.to_string(index=False, float_format=lambda v: f"{v:,.2f}", max_colwidth=70))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=300, help="nombre de prédictions profilées")
    p.add_argument("--explain", action="store_true", help="profiler aussi l'explication SHAP")
    p.add_argument("--top", type=int, default=20, help="nombre de fonctions affichées (toutes fonctions)")
    p.add_argument("--clients", type=Path, default=None, help="parquet/csv des clients (défaut : artifacts/)")
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="fichier .prof (pour snakeviz)")
    args = p.parse_args()

    settings = get_settings()
    path = args.clients or settings.clients_path
    if not path.exists():
        path = ROOT / "tests" / "fixtures" / "clients_sample.csv"
    clients = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    model = ScoringModel(settings.model_dir)

    print(f"Profilage de {args.n} prédictions{' + explications SHAP' if args.explain else ''} ({path.name})…")
    stats, timing = profile(model, clients, args.n, args.explain)
    print(
        f"Temps moyen par demande : {timing['sans_profileur_ms']:.1f} ms sans profileur, "
        f"{timing['avec_profileur_ms']:.1f} ms avec (le profileur ralentit chaque appel)."
    )

    _print_table(
        "Fonctions du projet (api/) — temps cumulé : la fonction et tout ce qu'elle appelle",
        function_table(stats, args.n, project_only=True),
        "cumulé_ms",
        50,
    )
    _print_table(
        f"Top {args.top} de toutes les fonctions — temps propre : hors sous-appels",
        function_table(stats, args.n),
        "propre_ms",
        args.top,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    stats.dump_stats(args.output)
    print(f"\nProfil complet : {args.output.relative_to(ROOT) if args.output.is_relative_to(ROOT) else args.output}")
    print(f"Vue graphique  : uvx snakeviz {args.output}")


if __name__ == "__main__":
    main()
