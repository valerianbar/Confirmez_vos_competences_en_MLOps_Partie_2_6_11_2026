"""Envoie des demandes de scoring à l'API pour alimenter le monitoring.

Usage :
    uv run python scripts/simulate_traffic.py --n 300              # trafic « normal »
    uv run python scripts/simulate_traffic.py --n 300 --drift 0.4  # scores externes dégradés de 40 %
    uv run python scripts/simulate_traffic.py --n 300 --delay 0.5  # étalé dans le temps (historique Prometheus)

Avec ``--drift``, les variables EXT_SOURCE_1/2/3 des clients sont réduites avant
l'envoi (``POST /predict``) : la distribution des scores se décale et le PSI du
dashboard doit passer en « dérive », de même que celui des variables EXT_SOURCE_*.
"""

from __future__ import annotations

import argparse
import time

import requests

EXT_SOURCES = ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--api-url", default="http://127.0.0.1:8000")
    p.add_argument("--n", type=int, default=200, help="nombre de clients à scorer")
    p.add_argument("--drift", type=float, default=0.0, help="baisse relative des EXT_SOURCE (0 à 1)")
    p.add_argument("--delay", type=float, default=0.0, help="pause entre deux requêtes, en secondes")
    args = p.parse_args()

    api = args.api_url.rstrip("/")
    session = requests.Session()
    ids = session.get(f"{api}/clients", params={"limit": args.n, "random": True}, timeout=30).json()["ids"]

    for i, client_id in enumerate(ids, start=1):
        if args.drift:
            features = session.get(f"{api}/clients/{client_id}", timeout=30).json()["features"]
            for key in EXT_SOURCES:
                if features.get(key) is not None:
                    features[key] *= 1 - args.drift
            r = session.post(f"{api}/predict", json={"client_id": client_id, "features": features}, timeout=30)
        else:
            r = session.get(f"{api}/clients/{client_id}/predict", timeout=30)
        r.raise_for_status()
        time.sleep(args.delay)
        if i % 50 == 0 or i == len(ids):
            print(f"{i}/{len(ids)} prédictions envoyées")

    s = session.get(f"{api}/monitoring/summary", timeout=30).json()
    psi = "—" if s["psi"] is None else f"{s['psi']:.3f}"
    print(
        f"Total journalisé : {s['n_predictions']} | taux de refus : {s['refusal_rate']:.1%} | "
        f"latence p95 : {s['latency_ms']['p95']:.1f} ms | PSI : {psi} ({s['psi_status']})"
    )
    drift = session.get(f"{api}/monitoring/drift", timeout=30)
    if drift.status_code == 404:
        print(
            f"⚠️  {api} ne connaît pas /monitoring/drift : c'est une ancienne version de l'API "
            "(par exemple un uvicorn lancé avant la mise à jour). Vérifier qui écoute sur le port : "
            "lsof -nP -iTCP:8000 -sTCP:LISTEN"
        )
    elif drift.ok and drift.json()["n_current"] >= 100:
        top = [f for f in drift.json()["features"] if f["status"] != "stable"][:5]
        summary = ", ".join(f"{f['feature']} {f['psi']:.2f}" for f in top) or "aucune"
        print(f"Variables en dérive (PSI, {drift.json()['n_current']} dernières prédictions) : {summary}")


if __name__ == "__main__":
    main()
