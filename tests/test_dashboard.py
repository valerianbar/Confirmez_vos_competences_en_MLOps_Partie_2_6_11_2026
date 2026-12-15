"""Dashboard Streamlit (AppTest) face à une vraie API, avec et sans base clients.

Sans base clients (image déployée sans données), le dashboard ne doit pas planter : les onglets
qui ont besoin d'un client l'indiquent, Monitoring et Modèle restent affichés.
"""

import base64
import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
import streamlit as st  # noqa: E402
import uvicorn  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

DASHBOARD = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"


@pytest.fixture
def live_api(monkeypatch, tmp_path, data_files):
    """Démarre l'API (uvicorn, dans un thread) et y branche le dashboard."""
    servers = []

    def start(with_clients: bool) -> None:
        clients = data_files["clients"] if with_clients else tmp_path / "absente.parquet"
        monkeypatch.setenv("CLIENTS_PATH", str(clients))
        monkeypatch.setenv("REFERENCE_PATH", str(data_files["reference"]))
        monkeypatch.setenv("PREDICTIONS_DB", str(tmp_path / "predictions.db"))
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config("api.main:app", host="127.0.0.1", port=port, log_level="warning"))
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        deadline = time.monotonic() + 30
        while not server.started and time.monotonic() < deadline:
            time.sleep(0.05)
        assert server.started, "l'API n'a pas démarré"
        servers.append((server, thread))
        monkeypatch.setenv("API_URL", f"http://127.0.0.1:{port}")
        monkeypatch.setenv("PROMETHEUS_URL", "http://127.0.0.1:9")  # pas de Prometheus en test
        st.cache_data.clear()  # pas de réponse mise en cache par un test précédent

    yield start
    for server, thread in servers:
        server.should_exit = True
        thread.join(timeout=10)


def run_dashboard() -> AppTest:
    return AppTest.from_file(str(DASHBOARD), default_timeout=90).run()


def test_dashboard_sans_base_clients(live_api):
    live_api(with_clients=False)
    at = run_dashboard()

    assert not at.exception
    assert "API connectée · base clients absente" in [w.value for w in at.warning]
    messages = [i.value for i in at.info]
    assert sum("aucune base clients" in m for m in messages) == 3  # Client, Comparaison, Simulation
    assert any(m.startswith("Aucune prédiction journalisée") for m in messages)  # Monitoring affiché


def test_dashboard_avec_base_clients(live_api, clients_raw):
    live_api(with_clients=True)
    at = run_dashboard()

    assert not at.exception
    first = int(clients_raw["SK_ID_CURR"].iloc[0])  # premier client de la base
    assert f"Client {first}" in [h.value for h in at.subheader]
    assert any("20 clients" in s.value for s in at.success)

    at.number_input(key="client_id").set_value(1).run()  # identifiant inconnu
    assert not at.exception
    assert any(e.value.startswith("Client 1 :") for e in at.error)
    assert any(h.value == "Suivi des prédictions servies par l'API" for h in at.subheader)  # Monitoring intact


def test_historique_prometheus_selon_la_configuration(live_api, monkeypatch):
    live_api(with_clients=True)  # le fixture configure un Prometheus injoignable
    at = run_dashboard()
    assert not at.exception
    assert any("Prometheus injoignable" in w.value for w in at.warning)

    monkeypatch.delenv("PROMETHEUS_URL")  # déploiement sans Prometheus (Render) : aucune requête
    at = run_dashboard()
    assert not at.exception
    assert any("ne sont pas déployés ici" in i.value for i in at.info)
    assert not any("Prometheus injoignable" in w.value for w in at.warning)


@pytest.fixture
def hosted_prometheus():
    """Faux Prometheus hébergé (type Grafana Cloud) : authentification HTTP Basic obligatoire."""
    expected = "Basic " + base64.b64encode(b"123456:jeton-lecture").decode()
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append(self.headers.get("Authorization"))
            ok = self.headers.get("Authorization") == expected
            body = {"status": "success", "data": {"resultType": "matrix", "result": []}} if ok else {"error": "unauthorized"}
            payload = json.dumps(body).encode()
            self.send_response(200 if ok else 401)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}/api/prom", seen
    server.shutdown()


def test_historique_prometheus_heberge_authentifie(live_api, hosted_prometheus, monkeypatch):
    live_api(with_clients=True)
    url, seen = hosted_prometheus
    monkeypatch.setenv("PROMETHEUS_URL", url)
    monkeypatch.setenv("PROMETHEUS_USER", "123456")
    monkeypatch.setenv("GRAFANA_URL", "https://exemple.grafana.net")

    monkeypatch.setenv("PROMETHEUS_URL", "https://prometheus-prod-….grafana.net/api/prom")  # exemple recopié tel quel
    monkeypatch.setenv("PROMETHEUS_TOKEN", "jeton-lecture")
    at = run_dashboard()
    assert not at.exception
    warning = next(w.value for w in at.warning if "Prometheus" in w.value)
    assert warning.startswith("Adresse Prometheus invalide") and "docker compose" not in warning

    st.cache_data.clear()
    monkeypatch.setenv("PROMETHEUS_URL", url)
    monkeypatch.setenv("PROMETHEUS_TOKEN", "mauvais-jeton")
    at = run_dashboard()
    assert not at.exception
    refused = next(w.value for w in at.warning if "refuse l'accès (code 401)" in w.value)
    assert "PROMETHEUS_URL" not in refused  # l'adresse est bonne : seuls les identifiants sont en cause

    st.cache_data.clear()
    seen.clear()
    monkeypatch.setenv("PROMETHEUS_TOKEN", "jeton-lecture")
    at = run_dashboard()
    assert not at.exception
    assert seen and all(h and h.startswith("Basic ") for h in seen)  # chaque requête est authentifiée
    assert not any("Historique" in w.value or "refuse" in w.value for w in at.warning)
    assert any("Grafana Cloud · tableaux de bord et alertes : https://exemple.grafana.net" in c.value for c in at.caption)
