"""Dashboard Streamlit — scoring crédit Home Credit.

Le dashboard ne charge pas le modèle : il interroge uniquement l'API FastAPI.

Lancer l'API      :  uv run uvicorn api.main:app
Lancer le dashboard :  uv run streamlit run dashboard/app.py
"""

from __future__ import annotations

import os
import time
from datetime import datetime, tzinfo
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

# 127.0.0.1 plutôt que localhost : sur macOS, localhost peut d'abord résoudre en IPv6 (::1)
# et tomber sur un autre service du même port (ex. un conteneur Docker), pas sur uvicorn.
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
# Prometheus (alimenté par OpenTelemetry) : historique des métriques, facultatif.
# Vide : pas d'historique Prometheus (déploiement sans Collector ni Prometheus, ex. Render). docker compose
# le définit ; en local hors Docker : PROMETHEUS_URL=http://127.0.0.1:9090 uv run streamlit run dashboard/app.py
PROMETHEUS_URL = os.getenv("PROMETHEUS_URL", "").rstrip("/")
# Adresse de Prometheus vue du navigateur (dans docker compose, PROMETHEUS_URL est un nom interne).
PROMETHEUS_PUBLIC_URL = os.getenv("PROMETHEUS_PUBLIC_URL", PROMETHEUS_URL).rstrip("/")
# Prometheus hébergé (Grafana Cloud) : PROMETHEUS_URL = https://prometheus-prod-….grafana.net/api/prom,
# authentification HTTP Basic avec l'identifiant de l'instance Prometheus et un jeton `metrics:read`.
PROMETHEUS_USER = os.getenv("PROMETHEUS_USER", "")
PROMETHEUS_TOKEN = os.getenv("PROMETHEUS_TOKEN", "")
PROMETHEUS_AUTH = (PROMETHEUS_USER, PROMETHEUS_TOKEN) if PROMETHEUS_USER and PROMETHEUS_TOKEN else None
GRAFANA_URL = os.getenv("GRAFANA_URL", "").rstrip("/")  # ex. https://<stack>.grafana.net (lien affiché)
PSI_MIN_PREDICTIONS = 100
DAYS_EMPLOYED_ANOMALY = 365243


def browser_timezone() -> tzinfo:
    """Fuseau horaire du navigateur (le conteneur Docker du dashboard est en UTC), sinon celui de la machine."""
    try:
        if st.context.timezone:
            return ZoneInfo(st.context.timezone)
    except (ZoneInfoNotFoundError, ValueError):
        pass
    return datetime.now().astimezone().tzinfo


LOCAL_TZ = browser_timezone()

st.set_page_config(page_title="Scoring crédit", page_icon="💳", layout="wide")

# --------------------------------------------------------------------------- palette
# Palette de référence (skill dataviz), validée en clair et en sombre.
_LIGHT = {"s1": "#2a78d6", "s2": "#eb6834", "up": "#e34948", "down": "#2a78d6", "muted": "#898781"}
_DARK = {"s1": "#3987e5", "s2": "#d95926", "up": "#e66767", "down": "#3987e5", "muted": "#898781"}
GOOD, WARNING, CRITICAL = "#0ca30c", "#fbb315", "#d03b3b"  # statuts (toujours avec icône + libellé)
STATUS_COLOR = {"stable": GOOD, "dérive modérée": WARNING, "dérive forte": CRITICAL, "insuffisant": "#898781"}
STATUS_ICON = {"stable": "✅", "dérive modérée": "⚠️", "dérive forte": "🚨", "insuffisant": "ℹ️"}
# (seuil, libellé, position du libellé) : de part et d'autre des lignes, pour qu'ils ne se
# chevauchent pas quand les deux seuils sont proches à l'écran.
PSI_THRESHOLDS = ((0.1, "0,1 · modérée", "bottom left"), (0.25, "0,25 · forte", "top left"))


def palette() -> dict[str, str]:
    try:
        return _DARK if st.context.theme.type == "dark" else _LIGHT
    except AttributeError:
        return _LIGHT


C = palette()

FEATURE_LABELS = {
    "EXT_SOURCE_1": "Score externe 1",
    "EXT_SOURCE_2": "Score externe 2",
    "EXT_SOURCE_3": "Score externe 3",
    "DAYS_BIRTH": "Âge",
    "DAYS_EMPLOYED": "Ancienneté dans l'emploi",
    "DAYS_ID_PUBLISH": "Ancienneté de la pièce d'identité",
    "DAYS_REGISTRATION": "Ancienneté de l'enregistrement",
    "DAYS_LAST_PHONE_CHANGE": "Dernier changement de téléphone",
    "AMT_INCOME_TOTAL": "Revenu annuel",
    "AMT_CREDIT": "Montant du crédit",
    "AMT_ANNUITY": "Annuité",
    "AMT_GOODS_PRICE": "Prix du bien financé",
    "CNT_CHILDREN": "Nombre d'enfants",
    "CNT_FAM_MEMBERS": "Taille du foyer",
    "CODE_GENDER": "Genre",
    "FLAG_OWN_CAR": "Possède une voiture",
    "FLAG_OWN_REALTY": "Possède un logement",
    "OWN_CAR_AGE": "Âge du véhicule",
    "NAME_CONTRACT_TYPE": "Type de contrat",
    "NAME_EDUCATION_TYPE": "Niveau d'études",
    "NAME_INCOME_TYPE": "Type de revenu",
    "NAME_FAMILY_STATUS": "Situation familiale",
    "NAME_HOUSING_TYPE": "Logement",
    "OCCUPATION_TYPE": "Profession",
    "ORGANIZATION_TYPE": "Secteur de l'employeur",
    "REGION_RATING_CLIENT_W_CITY": "Note de la région (ville)",
    "REGION_POPULATION_RELATIVE": "Densité de population de la région",
    "DEF_30_CNT_SOCIAL_CIRCLE": "Défauts dans l'entourage (30 j)",
    "DEF_60_CNT_SOCIAL_CIRCLE": "Défauts dans l'entourage (60 j)",
    "FLAG_DOCUMENT_3": "Document 3 fourni",
}

COMPARE_FEATURES = [
    "EXT_SOURCE_3",
    "EXT_SOURCE_2",
    "EXT_SOURCE_1",
    "DAYS_BIRTH",
    "DAYS_EMPLOYED",
    "AMT_INCOME_TOTAL",
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "AMT_GOODS_PRICE",
    "NAME_EDUCATION_TYPE",
    "NAME_INCOME_TYPE",
    "NAME_FAMILY_STATUS",
    "CODE_GENDER",
    "OCCUPATION_TYPE",
]

PROFILE_FEATURES = [
    "CODE_GENDER",
    "DAYS_BIRTH",
    "NAME_FAMILY_STATUS",
    "CNT_CHILDREN",
    "NAME_EDUCATION_TYPE",
    "NAME_INCOME_TYPE",
    "OCCUPATION_TYPE",
    "DAYS_EMPLOYED",
    "AMT_INCOME_TOTAL",
    "NAME_CONTRACT_TYPE",
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "AMT_GOODS_PRICE",
    "EXT_SOURCE_1",
    "EXT_SOURCE_2",
    "EXT_SOURCE_3",
]


def label(feature: str) -> str:
    return FEATURE_LABELS.get(feature, feature)


def fmt_number(value: float, decimals: int = 0) -> str:
    return f"{value:,.{decimals}f}".replace(",", " ")


def fmt_value(feature: str, value) -> str:
    """Valeur brute -> texte lisible (jours -> années, montants, etc.)."""
    if value is None:
        return "non renseigné"
    if isinstance(value, str):
        return value
    if feature == "DAYS_BIRTH":
        return f"{abs(value) / 365:.0f} ans"
    if feature == "DAYS_EMPLOYED":
        return "non renseignée (anomalie)" if value == DAYS_EMPLOYED_ANOMALY else f"{abs(value) / 365:.1f} ans"
    if feature.startswith("DAYS_"):
        return f"{fmt_number(abs(value))} jours"
    if feature.startswith("AMT_"):
        return fmt_number(value)
    if feature.startswith("EXT_SOURCE"):
        return f"{value:.3f}"
    if float(value).is_integer():
        return str(int(value))
    return f"{value:.3g}"


def display_scale(feature: str) -> tuple[float, str]:
    """(facteur, unité) pour afficher une variable numérique sur un axe."""
    if feature in ("DAYS_BIRTH", "DAYS_EMPLOYED"):
        return -1 / 365, "années"
    if feature.startswith("DAYS_"):
        return -1, "jours"
    return 1, ""


def pct(value: float | None, decimals: int = 1) -> str:
    return "—" if value is None else f"{100 * value:.{decimals}f} %"


def chart(fig: go.Figure, height: int = 380) -> None:
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        barcornerradius=4,
        hoverlabel=dict(namelength=-1),
    )
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})


# --------------------------------------------------------------------------- API


class ApiError(RuntimeError):
    pass


def _call(method: str, path: str, **kwargs) -> dict | list:
    try:
        response = requests.request(method, f"{API_URL}{path}", timeout=30, **kwargs)
    except requests.ConnectionError as exc:
        raise ApiError(f"API injoignable sur {API_URL}") from exc
    if not response.ok:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        if isinstance(detail, list):  # erreurs de validation Pydantic (422)
            detail = " · ".join(
                f"{label(str(e['loc'][-1]))} : {e['msg']}" if isinstance(e, dict) and e.get("loc") else str(e)
                for e in detail
            )
        raise ApiError(f"{response.status_code} — {detail}")
    return response.json()


def api_get(path: str, **params) -> dict | list:
    return _call("GET", path, params=params or None)


def api_post(path: str, payload: dict, **params) -> dict:
    return _call("POST", path, json=payload, params=params or None)


class PrometheusError(RuntimeError):
    pass


class PrometheusNotConfigured(PrometheusError):
    """PROMETHEUS_URL non défini : l'historique n'est pas déployé dans cet environnement."""


class PrometheusAuthError(PrometheusError):
    """Prometheus joint mais identifiants refusés (401/403) : l'adresse est bonne."""


def require_prometheus() -> None:
    if not PROMETHEUS_URL:
        raise PrometheusNotConfigured("Prometheus non configuré (variable PROMETHEUS_URL)")


def _prom_get(path: str, params: dict) -> list[dict]:
    """Appel à l'API HTTP de Prometheus (authentifié si PROMETHEUS_USER / PROMETHEUS_TOKEN) : `data.result`."""
    require_prometheus()
    try:
        response = requests.get(f"{PROMETHEUS_URL}{path}", params=params, auth=PROMETHEUS_AUTH, timeout=10)
    except (requests.exceptions.InvalidURL, requests.exceptions.MissingSchema) as exc:
        raise PrometheusError(f"Adresse Prometheus invalide : {PROMETHEUS_URL}") from exc
    except requests.RequestException as exc:
        raise PrometheusError(f"Prometheus injoignable sur {PROMETHEUS_URL}") from exc
    if response.status_code in (401, 403):
        raise PrometheusAuthError(
            f"Prometheus refuse l'accès (code {response.status_code}) : vérifier PROMETHEUS_USER "
            "(numéro de l'instance Prometheus, différent de celui de l'OTLP) et PROMETHEUS_TOKEN (jeton `glc_…` "
            "d'une access policy avec le droit metrics:read sur cette stack, pas la valeur `Authorization=Basic …`)"
        )
    if not response.ok:
        raise PrometheusError(f"Prometheus a répondu {response.status_code} sur {PROMETHEUS_URL}{path}")
    return response.json()["data"]["result"]


def prom_range(query: str, minutes: int) -> pd.DataFrame:
    """Série temporelle PromQL sur les `minutes` dernières minutes (colonnes : time, labels, value)."""
    frame = _prom_range_utc(query, minutes)
    return frame.assign(time=frame["time"].dt.tz_convert(LOCAL_TZ)) if len(frame) else frame


@st.cache_data(ttl=15, show_spinner=False)
def _prom_range_utc(query: str, minutes: int) -> pd.DataFrame:
    """Requête Prometheus mise en cache, heures en UTC (converties ensuite au fuseau du navigateur)."""
    end = time.time()
    step = max(15, minutes * 60 // 240)  # au plus ~240 points par série
    result = _prom_get("/api/v1/query_range", {"query": query, "start": end - minutes * 60, "end": end, "step": step})
    rows = [
        {"time": pd.Timestamp(float(t), unit="s", tz="UTC"), **serie["metric"], "value": float(v)}
        for serie in result
        for t, v in serie["values"]
    ]
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=["time", "value"])


@st.cache_data(ttl=15, show_spinner=False)
def prom_query(query: str) -> pd.DataFrame:
    """Requête PromQL instantanée (une ligne par série : labels + value)."""
    rows = [{**serie["metric"], "value": float(serie["value"][1])} for serie in _prom_get("/api/v1/query", {"query": query})]
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=["value"])


def prom_scalar(query: str) -> float | None:
    """Valeur actuelle d'une requête PromQL qui renvoie une seule série (None si pas de donnée)."""
    result = prom_query(query)
    return None if result.empty or pd.isna(result["value"].iloc[0]) else float(result["value"].iloc[0])


# CPU du processus de l'API (instrumentation système OpenTelemetry) : rate(temps CPU) = cœurs occupés.
CPU_RATE = "sum by (type) (rate(process_cpu_time_seconds_total[1m]))"
CPU_MODES = {"user": ("Utilisateur", "s1"), "system": ("Système", "s2")}


def function_timings(minutes: int) -> pd.DataFrame:
    """Temps d'exécution des fonctions @timed de l'API sur la période (métrique OpenTelemetry)."""
    metric, window = "scoring_function_duration_milliseconds", f"{minutes}m"
    queries = {
        "appels": f"sum by (function) (increase({metric}_count[{window}]))",
        "total_ms": f"sum by (function) (increase({metric}_sum[{window}]))",
        "p95_ms": f"histogram_quantile(0.95, sum by (le, function) (rate({metric}_bucket[{window}])))",
    }
    results = {name: prom_query(query) for name, query in queries.items()}
    if any(result.empty for result in results.values()):
        return pd.DataFrame()
    frames = [result.set_index("function")["value"].rename(name) for name, result in results.items()]
    table = pd.concat(frames, axis=1).reset_index().dropna()
    table = table[table["appels"] > 0]
    table["moyenne_ms"] = table["total_ms"] / table["appels"]
    table["appels"] = table["appels"].round().astype(int)  # increase() extrapole : valeur décimale
    return table.sort_values("total_ms", ascending=False)


def add_psi_thresholds(fig: go.Figure, axis: str = "y") -> None:
    """Seuils usuels du PSI en lignes pointillées (libellées sur les courbes ; sur les barres
    horizontales, le texte masquerait la première barre : la légende est dans une note)."""
    for value, text, position in PSI_THRESHOLDS:
        line = dict(color=C["muted"], width=1, dash="dash")
        if axis == "y":
            fig.add_hline(y=value, line=line, annotation_text=text, annotation_position=position,
                          annotation_font_color=C["muted"])
        else:
            fig.add_vline(x=value, line=line)


@st.cache_data(ttl=300, show_spinner=False)
def get_model_info() -> dict:
    return api_get("/model", top=20)


@st.cache_data(ttl=300, show_spinner=False)
def get_client(client_id: int) -> dict:
    return api_get(f"/clients/{client_id}")


@st.cache_data(ttl=600, show_spinner=False)
def get_prediction(client_id: int) -> dict:
    # mis en cache : un client consulté n'est journalisé qu'une fois (pas à chaque rerun)
    return api_get(f"/clients/{client_id}/predict")


@st.cache_data(ttl=600, show_spinner=False)
def get_explanation(client_id: int, top: int) -> dict:
    return api_get(f"/clients/{client_id}/explain", top=top)


@st.cache_data(ttl=600, show_spinner=False)
def get_population(feature: str, bins: int = 20) -> dict:
    return api_get(f"/population/{feature}", bins=bins)


# --------------------------------------------------------------------------- sidebar

try:
    health = api_get("/health")
    if "model_name" not in health:
        raise ApiError(
            f"Un service répond sur {API_URL}, mais ce n'est pas l'API de scoring : "
            "le port est probablement occupé par une autre application (par exemple un conteneur Docker)."
        )
    model_info = get_model_info()
except ApiError as exc:
    st.error(str(exc), title="API de scoring introuvable")
    st.markdown(
        "Lancez l'API dans un terminal, puis rechargez la page. "
        "Si le port 8000 est déjà pris (`lsof -i :8000`), utilisez un autre port :"
    )
    st.code(
        "uv run uvicorn api.main:app --port 8001\n"
        "API_URL=http://127.0.0.1:8001 uv run streamlit run dashboard/app.py",
        language="bash",
    )
    st.stop()

THRESHOLD = model_info["threshold"]

with st.sidebar:
    st.title("💳 Scoring crédit")
    st.caption(
        f"Modèle **{health['model_name']}** v{health['model_version']} "
        f"(@{model_info['alias']}) · seuil métier **{pct(THRESHOLD, 0)}**"
    )
    if health["clients_loaded"] > 0:
        st.success(f"API connectée · {fmt_number(health['clients_loaded'])} clients", icon="✅")
        if "client_id" not in st.session_state:
            st.session_state.client_id = api_get("/clients", limit=1)["ids"][0]  # premier client de la base
        if st.button("🎲 Client au hasard", width="stretch"):
            st.session_state.client_id = api_get("/clients", limit=1, random=True)["ids"][0]
        client_id: int | None = int(st.number_input("Identifiant client (SK_ID_CURR)", step=1, key="client_id"))
    else:
        st.warning("API connectée · base clients absente", icon="⚠️")
        client_id = None
    st.caption(f"API : `{API_URL}` · [documentation]({API_URL}/docs)")

# Client sélectionné. S'il manque (base non chargée par l'API, identifiant inconnu), seuls les onglets
# Client, Comparaison et Simulation le signalent : Monitoring et Modèle restent utilisables.
client: dict | None = None
prediction: dict | None = None
client_problem = ""
if client_id is not None:
    try:
        client = get_client(client_id)
        prediction = get_prediction(client_id)
    except ApiError as exc:
        client_problem = f"Client {client_id} : {exc}"
features: dict = client["features"] if client else {}


def client_unavailable() -> None:
    """Contenu des onglets qui ont besoin d'un client, quand aucun n'est disponible."""
    if client_problem:
        st.error(client_problem)
        return
    st.info(
        "L'API n'a chargé aucune base clients : ni la base complète (`scripts/export_model.py`), ni "
        "l'échantillon de démonstration `artifacts/demo/`. Cet onglet a besoin d'un client ; les onglets "
        "**Monitoring** et **Modèle** restent disponibles, et l'API score toujours les demandes saisies "
        f"manuellement ([`POST /predict`]({API_URL}/docs)).",
        title="Base clients absente",
    )

tab_client, tab_compare, tab_sim, tab_monitoring, tab_model = st.tabs(
    ["🔎 Client", "👥 Comparaison", "🧪 Simulation", "📈 Monitoring", "ℹ️ Modèle"]
)


def decision_badge(pred: dict) -> str:
    return "⛔ Refusé" if pred["refused"] else "✅ Accordé"


def score_bullet(score: float, refused: bool) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge",
            value=100 * score,
            gauge=dict(
                shape="bullet",
                axis=dict(range=[0, 100], ticksuffix=" %"),
                bar=dict(color=CRITICAL if refused else GOOD, thickness=0.45),
                threshold=dict(line=dict(color=C["muted"], width=3), thickness=0.9, value=100 * THRESHOLD),
                steps=[dict(range=[0, 100 * THRESHOLD], color="rgba(12,163,12,0.10)"),
                       dict(range=[100 * THRESHOLD, 100], color="rgba(208,59,59,0.10)")],
            ),
            domain=dict(x=[0, 1], y=[0, 1]),
        )
    )
    fig.update_layout(height=90, margin=dict(l=10, r=20, t=10, b=25))
    return fig


# --------------------------------------------------------------------------- onglet Client

with tab_client:
    if client is None:
        client_unavailable()
    else:
        st.subheader(f"Client {client_id}")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Probabilité de défaut", pct(prediction["score"]))
        m2.metric("Seuil métier", pct(THRESHOLD, 0))
        m3.metric("Décision", decision_badge(prediction))
        gap = prediction["score"] - THRESHOLD
        m4.metric("Écart au seuil", f"{100 * gap:+.1f} pts")
        st.plotly_chart(score_bullet(prediction["score"], prediction["refused"]), width="stretch",
                        config={"displayModeBar": False})
        st.caption(
            "Le crédit est refusé quand la probabilité de défaut atteint le seuil métier "
            f"({pct(THRESHOLD, 0)}). Le seuil minimise le coût total : un défaut non détecté coûte "
            "10 fois plus cher qu'un bon client refusé. Le modèle est entraîné avec des classes "
            "rééquilibrées : la probabilité est un score de risque relatif, pas un taux de défaut réel."
        )

        col_profile, col_shap = st.columns([2, 3], gap="large")
        with col_profile:
            st.markdown("#### Profil")
            rows = [{"Variable": label(f), "Valeur": fmt_value(f, features.get(f))} for f in PROFILE_FEATURES]
            income, annuity = features.get("AMT_INCOME_TOTAL"), features.get("AMT_ANNUITY")
            if income and annuity:
                rows.insert(11, {"Variable": "Taux d'effort (annuité / revenu)", "Valeur": pct(annuity / income)})
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=640)

        with col_shap:
            st.markdown("#### Pourquoi ce score ?")
            top = st.slider("Nombre de variables affichées", 5, 20, 10, key="shap_top")
            explanation = get_explanation(client_id, top)
            contrib = pd.DataFrame(explanation["contributions"])
            contrib["libellé"] = [f"{label(f)} = {fmt_value(f, v)}" for f, v in zip(contrib.feature, contrib.value)]
            contrib = pd.concat(
                [contrib, pd.DataFrame([{"libellé": "Autres variables", "contribution": explanation["others"]}])],
                ignore_index=True,
            ).iloc[::-1]

            fig = go.Figure()
            for positive, name, color in [(True, "Augmente le risque", C["up"]), (False, "Diminue le risque", C["down"])]:
                part = contrib[(contrib.contribution > 0) == positive]
                fig.add_bar(
                    x=part.contribution, y=part["libellé"], orientation="h", name=name, marker_color=color,
                    hovertemplate="%{y}<br>contribution : %{x:+.3f}<extra></extra>",
                )
            fig.update_layout(barmode="relative", bargap=0.25,
                              xaxis_title="Contribution au score (log-odds, valeurs SHAP)",
                              yaxis=dict(categoryorder="array", categoryarray=list(contrib["libellé"])))
            chart(fig, height=max(360, 34 * len(contrib) + 80))
            st.caption(
                "Chaque barre indique de combien une variable du client déplace son score par rapport "
                "au client moyen. Les variables catégorielles sont regroupées (somme de leurs modalités)."
            )
            with st.expander("Voir les données"):
                st.dataframe(contrib.iloc[::-1][["libellé", "contribution"]], hide_index=True, width="stretch")


# --------------------------------------------------------------------------- onglet Comparaison

with tab_compare:
    if client is None:
        client_unavailable()
    else:
        st.subheader("Le client face à la population de référence")
        feature = st.selectbox("Variable", COMPARE_FEATURES, format_func=label)
        pop = get_population(feature)
        value = features.get(feature)
        st.caption(
            f"Échantillon de {fmt_number(pop['n_reference'])} clients de l'entraînement "
            f"(taux de défaut moyen {pct(pop['overall_default_rate'])}). "
            f"Valeur du client : **{fmt_value(feature, value)}**."
        )

        table = pd.DataFrame({
            "Classe": pop["labels"],
            "Part des clients remboursés": pop["repaid_share"],
            "Part des clients en défaut": pop["default_share"],
            "Taux de défaut": pop["default_rate"],
        })

        if pop["kind"] == "numeric":
            factor, unit = display_scale(feature)
            x = [float(v) * factor for v in pop["labels"]]
            fig = go.Figure()
            for name, shares, color in [("Remboursé", pop["repaid_share"], C["s1"]),
                                        ("Défaut", pop["default_share"], C["s2"])]:
                fig.add_scatter(x=x, y=shares, name=name, mode="lines", line=dict(color=color, width=2),
                                hovertemplate=f"{name}<br>%{{x:.3g}} {unit}<br>%{{y:.1%}} des clients<extra></extra>")
                peak = max(range(len(shares)), key=shares.__getitem__)
                fig.add_annotation(x=x[peak], y=shares[peak], text=name, showarrow=False, yshift=12,
                                   font=dict(color=color))
            if value is not None and not (feature == "DAYS_EMPLOYED" and value == DAYS_EMPLOYED_ANOMALY):
                fig.add_vline(x=float(value) * factor, line=dict(color=C["muted"], width=2),
                              annotation_text="Client", annotation_position="top")
            fig.update_layout(xaxis_title=f"{label(feature)} {f'({unit})' if unit else ''}",
                              yaxis_title="Part des clients", yaxis_tickformat=".0%")
            chart(fig, height=420)
        else:
            rates = [r if r is not None else 0 for r in pop["default_rate"]]
            colors = [C["s1"] if lbl == value else C["muted"] for lbl in pop["labels"]]
            fig = go.Figure(go.Bar(
                x=rates, y=pop["labels"], orientation="h", marker_color=colors,
                hovertemplate="%{y}<br>taux de défaut : %{x:.1%}<extra></extra>",
            ))
            fig.add_vline(x=pop["overall_default_rate"], line=dict(color=C["muted"], width=1),
                          annotation_text="moyenne", annotation_position="top")
            fig.update_layout(xaxis_title="Taux de défaut observé", xaxis_tickformat=".0%", bargap=0.25,
                              yaxis=dict(autorange="reversed"), showlegend=False)
            chart(fig, height=max(320, 32 * len(rates) + 80))
            st.caption("En bleu : la modalité du client. Modalités classées de la plus à la moins fréquente.")

        with st.expander("Voir les données"):
            st.dataframe(table, hide_index=True, width="stretch")


# --------------------------------------------------------------------------- onglet Simulation

with tab_sim:
    if client is None:
        client_unavailable()
    else:
        st.subheader("Simulation : et si la demande changeait ?")
        st.caption("Modifiez quelques variables du client puis recalculez le score avec l'API (`POST /predict`).")
        categories = model_info["categories"]

        def number(key: str, title: str, **kwargs) -> float | None:
            return st.number_input(title, value=features.get(key), key=f"sim_{client_id}_{key}", **kwargs)

        with st.form(f"simulation_{client_id}"):
            c1, c2, c3 = st.columns(3)
            with c1:
                income = number("AMT_INCOME_TOTAL", "Revenu annuel", min_value=0.0, step=1000.0, format="%.0f")
                credit = number("AMT_CREDIT", "Montant du crédit", min_value=0.0, step=1000.0, format="%.0f")
                annuity = number("AMT_ANNUITY", "Annuité", min_value=0.0, step=100.0, format="%.0f")
                goods = number("AMT_GOODS_PRICE", "Prix du bien financé", min_value=0.0, step=1000.0, format="%.0f")
            with c2:
                age = st.number_input("Âge (années)", 18, 100, int(round(abs(features["DAYS_BIRTH"]) / 365)),
                                      key=f"sim_{client_id}_age")
                children = number("CNT_CHILDREN", "Nombre d'enfants", min_value=0.0, step=1.0, format="%.0f")
                education_options = categories["NAME_EDUCATION_TYPE"]
                current = features.get("NAME_EDUCATION_TYPE")
                education = st.selectbox(
                    "Niveau d'études", education_options,
                    index=education_options.index(current) if current in education_options else 0,
                    key=f"sim_{client_id}_edu",
                )
            with c3:
                ext = {k: number(k, label(k) + " (vide = inconnu)", min_value=0.0, max_value=1.0, step=0.01, format="%.3f")
                       for k in ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3")}
            submitted = st.form_submit_button("Recalculer le score", type="primary")

        if submitted:
            payload = {k: v for k, v in features.items()}
            payload.update({
                "AMT_INCOME_TOTAL": income, "AMT_CREDIT": credit, "AMT_ANNUITY": annuity,
                "AMT_GOODS_PRICE": goods, "DAYS_BIRTH": -age * 365, "CNT_CHILDREN": children,
                "NAME_EDUCATION_TYPE": education, **ext,
            })
            try:
                simulated = api_post("/predict", {"client_id": client_id, "features": payload})
            except ApiError as exc:
                st.error(str(exc))
            else:
                s1, s2, s3 = st.columns(3)
                s1.metric("Score initial", pct(prediction["score"]))
                s1.caption(f"Décision initiale : {decision_badge(prediction)}")
                s2.metric("Score simulé", pct(simulated["score"]),
                          f"{100 * (simulated['score'] - prediction['score']):+.1f} pts", delta_color="inverse")
                s3.metric("Décision simulée", decision_badge(simulated))
                for warning in simulated["warnings"]:
                    st.warning(warning)


# --------------------------------------------------------------------------- onglet Monitoring

with tab_monitoring:
    head, refresh = st.columns([4, 1])
    head.subheader("Suivi des prédictions servies par l'API")
    if refresh.button("🔄 Rafraîchir", width="stretch",
                      help="Relit le journal de l'API et Prometheus (sans attendre l'expiration du cache)."):
        # Le clic relance déjà la page ; il faut en plus vider le cache (15 s) des requêtes Prometheus,
        # sinon l'historique, le CPU et le temps par fonction resteraient identiques.
        _prom_range_utc.clear()
        prom_query.clear()
    refresh.caption(f"Mis à jour à {datetime.now(LOCAL_TZ):%H:%M:%S}")
    summary = api_get("/monitoring/summary")

    if summary["n_predictions"] == 0:
        st.info("Aucune prédiction journalisée pour l'instant. Pour générer du trafic :")
        st.code("uv run python scripts/simulate_traffic.py --n 300", language="bash")
    else:
        status_icon = STATUS_ICON
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Prédictions servies", fmt_number(summary["n_predictions"]))
        k2.metric("Taux de refus", pct(summary["refusal_rate"]))
        k3.metric("Latence médiane", f"{summary['latency_ms']['p50']:.1f} ms")
        k4.metric("Latence p95", f"{summary['latency_ms']['p95']:.1f} ms")
        psi = summary["psi"]
        k5.metric("Dérive du score (PSI)", "—" if psi is None else f"{psi:.3f}")
        k5.markdown(f"{status_icon[summary['psi_status']]} {summary['psi_status']}")
        st.caption(
            "PSI : indice de stabilité de la distribution des scores servis par rapport à la référence "
            "d'entraînement (< 0.1 stable · 0.1 à 0.25 dérive modérée · > 0.25 dérive forte). "
            "Il est calculé à partir de 100 prédictions."
        )

        st.markdown("##### Distribution des scores : production vs référence")
        hist = summary["score_histogram"]
        edges = hist["edges"]
        centers = [(a + b) / 2 for a, b in zip(edges[:-1], edges[1:])]
        fig = go.Figure()
        if hist["reference"] is not None:
            fig.add_bar(x=centers, y=hist["reference"], name="Référence (entraînement)", marker_color=C["muted"],
                        hovertemplate="score %{x:.0%}<br>%{y:.1%} des clients<extra>Référence</extra>")
        fig.add_bar(x=centers, y=hist["current"], name="Production (API)", marker_color=C["s1"],
                    hovertemplate="score %{x:.0%}<br>%{y:.1%} des prédictions<extra>Production</extra>")
        fig.add_vline(x=THRESHOLD, line=dict(color=C["muted"], width=2),
                      annotation_text="seuil", annotation_position="top")
        fig.update_layout(barmode="group", bargap=0.2,
                          xaxis=dict(title="Probabilité de défaut", tickformat=".0%", range=[0, 1]),
                          yaxis=dict(title="Part", tickformat=".0%"))
        chart(fig)

        logs = pd.DataFrame(api_get("/monitoring/predictions", limit=2000))
        logs["timestamp"] = pd.to_datetime(logs["timestamp"]).dt.tz_convert(LOCAL_TZ)
        logs["décision"] = logs["refused"].map({1: "Refusé", 0: "Accordé"})

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("##### Scores dans le temps")
            fig = go.Figure()
            for name, color in [("Accordé", GOOD), ("Refusé", CRITICAL)]:
                part = logs[logs["décision"] == name]
                fig.add_scatter(
                    x=part.timestamp, y=part.score, mode="markers", name=f"{'✅' if name == 'Accordé' else '⛔'} {name}",
                    marker=dict(color=color, size=8, line=dict(width=1, color="rgba(255,255,255,0.8)")),
                    customdata=part.client_id,
                    hovertemplate="%{x|%H:%M:%S}<br>client %{customdata}<br>score %{y:.1%}<extra></extra>",
                )
            fig.add_hline(y=THRESHOLD, line=dict(color=C["muted"], width=2))
            fig.update_layout(yaxis=dict(title="Probabilité de défaut", tickformat=".0%", range=[0, 1]))
            chart(fig)
        with col_b:
            st.markdown("##### Latence d'inférence")
            ordered = logs.sort_values("id")
            fig = go.Figure(go.Scatter(
                x=ordered.timestamp, y=ordered.latency_ms, mode="lines", line=dict(color=C["s1"], width=2),
                hovertemplate="%{x|%H:%M:%S}<br>%{y:.1f} ms<extra></extra>",
            ))
            fig.update_layout(yaxis_title="ms", showlegend=False)
            chart(fig)

        # ------------------------------------------------------------ dérive des variables d'entrée
        st.divider()
        st.markdown("#### Dérive des variables d'entrée")
        try:
            drift = api_get("/monitoring/drift")
        except ApiError as exc:
            st.warning(str(exc), title="Dérive indisponible")
            drift = None

        if drift is not None and drift["n_current"] < PSI_MIN_PREDICTIONS:
            st.info(
                f"{drift['n_current']} prédiction(s) avec variables journalisées : le PSI est calculé à partir "
                f"de {PSI_MIN_PREDICTIONS}. Les prédictions antérieures au suivi des variables ne comptent pas.",
                title="Fenêtre encore insuffisante",
            )
        elif drift is not None:
            features = pd.DataFrame(drift["features"])
            counts = features["status"].value_counts()
            d1, d2, d3, d4 = st.columns(4)
            d1.metric("Variables suivies", len(features))
            d2.metric(f"{STATUS_ICON['stable']} Stables", int(counts.get("stable", 0)))
            d3.metric(f"{STATUS_ICON['dérive modérée']} Dérive modérée", int(counts.get("dérive modérée", 0)))
            d4.metric(f"{STATUS_ICON['dérive forte']} Dérive forte", int(counts.get("dérive forte", 0)))
            st.caption(
                f"PSI de chaque variable entre la référence d'entraînement et les {drift['n_current']} dernières "
                "prédictions. Variables suivies : les 20 plus importantes du modèle. Les valeurs manquantes "
                "comptent comme une classe : leur hausse est aussi une dérive. Sous ~500 prédictions, le bruit "
                "d'échantillonnage peut à lui seul atteindre 0,1."
            )

            col_psi, col_dist = st.columns(2)
            with col_psi:
                st.markdown("##### PSI par variable")
                st.caption("Pointillés : seuils 0,1 (dérive modérée) et 0,25 (dérive forte).")
                ordered = features.sort_values("psi", ascending=True)  # la plus forte dérive en haut
                names = [f"{STATUS_ICON[status]} {label(f)}" for f, status in zip(ordered.feature, ordered.status)]
                missing = [
                    f"manquants : {pct(r)} réf. → {pct(c)} prod."
                    for r, c in zip(ordered.missing_reference, ordered.missing_current)
                ]
                fig = go.Figure(go.Bar(
                    x=ordered.psi, y=names, orientation="h",
                    marker_color=[STATUS_COLOR[x] for x in ordered.status],
                    customdata=list(zip(ordered.status, missing)),
                    hovertemplate="%{y}<br>PSI %{x:.3f} · %{customdata[0]}<br>%{customdata[1]}<extra></extra>",
                ))
                add_psi_thresholds(fig, axis="x")
                fig.update_layout(xaxis=dict(title="PSI", rangemode="tozero"), bargap=0.25, showlegend=False)
                chart(fig, height=24 * len(ordered) + 110)

            with col_dist:
                st.markdown("##### Distribution : référence vs production")
                most_drifting = features.sort_values("psi", ascending=False).feature.iloc[0]
                st.session_state.setdefault("drift_feature", most_drifting)
                feature = st.selectbox(
                    "Variable", sorted(features.feature, key=label), format_func=label, key="drift_feature"
                )
                dist = api_get(f"/monitoring/drift/{feature}")
                fig = go.Figure()
                fig.add_bar(x=dist["labels"], y=dist["reference"], name="Référence (entraînement)",
                            marker_color=C["muted"],
                            hovertemplate="%{x}<br>%{y:.1%} des clients<extra>Référence</extra>")
                fig.add_bar(x=dist["labels"], y=dist["current"], name="Production (API)", marker_color=C["s1"],
                            hovertemplate="%{x}<br>%{y:.1%} des prédictions<extra>Production</extra>")
                fig.update_layout(barmode="group", bargap=0.2, yaxis=dict(title="Part", tickformat=".0%"),
                                  xaxis=dict(title="Déciles de la référence" if dist["kind"] == "numeric"
                                             else "Modalités", type="category"))
                chart(fig, height=24 * len(features) + 20)
                psi = dist["psi"]
                st.caption(
                    f"{STATUS_ICON[dist['status']]} PSI = {'—' if psi is None else f'{psi:.3f}'} "
                    f"({dist['status']}) sur {dist['n_current']} prédictions."
                )

        # ------------------------------------------------------------ historique Prometheus
        st.divider()
        st.markdown("#### Historique des métriques (OpenTelemetry → Prometheus)")
        minutes = st.segmented_control(
            "Période", [15, 60, 360, 1440], default=60, required=True, key="prom_minutes",
            format_func=lambda m: f"{m} min" if m < 60 else f"{m // 60} h",
        ) if PROMETHEUS_URL else 60
        try:
            score_psi = prom_range("max(scoring_drift_score_psi)", minutes)
        except PrometheusNotConfigured:
            st.info(
                "L'historique des métriques OpenTelemetry de l'API (PSI dans le temps, débit, latence, CPU, "
                "temps par fonction) passe par l'OpenTelemetry Collector et Prometheus, qui ne sont pas "
                "déployés ici : ils tournent en local avec `docker compose up --build`. Le journal des "
                "prédictions et la dérive ci-dessus sont calculés en direct par l'API et restent à jour.",
                title="Historique non configuré sur ce déploiement",
            )
        except PrometheusError as exc:
            hint = (
                "Vérifier `PROMETHEUS_URL` : l'adresse publique du Prometheus de Grafana Cloud (grafana.com → "
                "ta stack → Prometheus → Details), terminée par `/api/prom`. Les adresses en `.internal.grafana.net` "
                "(source de données vue depuis Grafana) ne sont joignables que depuis Grafana."
                if PROMETHEUS_AUTH else
                "L'historique est alimenté par les métriques OpenTelemetry de l'API, via l'OpenTelemetry "
                "Collector et Prometheus : vérifier qu'ils tournent (`docker compose ps`)."
            )
            st.warning(exc if isinstance(exc, PrometheusAuthError) else f"{exc}. {hint}", title="Historique indisponible")
        else:
            if drift is not None and drift["n_current"] >= PSI_MIN_PREDICTIONS:
                top = pd.DataFrame(drift["features"]).sort_values("psi", ascending=False).feature
                st.session_state.setdefault("prom_features", list(top.head(3)))
                options = sorted(top, key=label)
            else:
                st.session_state.setdefault("prom_features", [])
                options = st.session_state["prom_features"]
            selected = st.multiselect("Variables", options, format_func=label, key="prom_features",
                                      max_selections=3, placeholder="Choisir jusqu'à 3 variables")
            feature_psi = (
                prom_range(f'max by (feature) (scoring_drift_psi{{feature=~"{"|".join(selected)}"}})', minutes)
                if selected else pd.DataFrame(columns=["time", "feature", "value"])
            )

            panels = [("Score (probabilité de défaut)", score_psi)] + [
                (label(f), feature_psi[feature_psi["feature"] == f] if "feature" in feature_psi else feature_psi)
                for f in selected
            ]
            st.caption(
                "PSI dans le temps, calculé par l'API sur la fenêtre des dernières prédictions et exporté "
                "toutes les 15 s (un graphe par variable)."
            )
            for row in range(0, len(panels), 2):
                for column, (title, data) in zip(st.columns(2), panels[row:row + 2]):
                    with column:
                        st.markdown(f"##### {title}")
                        if data.empty:
                            st.caption("Pas encore de point sur cette période (au moins 100 prédictions).")
                            continue
                        fig = go.Figure(go.Scatter(
                            x=data.time, y=data.value, mode="lines", line=dict(color=C["s1"], width=2),
                            hovertemplate="%{x|%d/%m %H:%M:%S}<br>PSI %{y:.3f}<extra></extra>",
                        ))
                        add_psi_thresholds(fig)
                        fig.update_layout(showlegend=False,
                                          yaxis=dict(title="PSI", range=[0, max(0.3, 1.1 * data.value.max())]))
                        chart(fig, height=260)

            col_rate, col_latency = st.columns(2)
            with col_rate:
                st.markdown("##### Prédictions par minute")
                rate = prom_range("sum by (decision) (rate(scoring_predictions_total[2m])) * 60", minutes)
                fig = go.Figure()
                for decision, color, icon in [("accordé", GOOD, "✅"), ("refusé", CRITICAL, "⛔")]:
                    part = rate[rate["decision"] == decision] if "decision" in rate else rate.iloc[0:0]
                    fig.add_scatter(x=part.time, y=part.value, mode="lines", name=f"{icon} {decision.capitalize()}",
                                    line=dict(color=color, width=2),
                                    hovertemplate="%{x|%H:%M:%S}<br>%{y:.1f} / min<extra></extra>")
                fig.update_layout(yaxis=dict(title="prédictions / min", rangemode="tozero"))
                chart(fig, height=280)
            with col_latency:
                st.markdown("##### Latence d'inférence p95")
                p95 = prom_range(
                    "histogram_quantile(0.95, sum by (le) (rate(scoring_inference_duration_milliseconds_bucket[5m])))",
                    minutes,
                )
                fig = go.Figure(go.Scatter(x=p95.time, y=p95.value, mode="lines",
                                           line=dict(color=C["s1"], width=2),
                                           hovertemplate="%{x|%H:%M:%S}<br>%{y:.1f} ms<extra></extra>"))
                fig.update_layout(showlegend=False, yaxis=dict(title="ms", rangemode="tozero"))
                chart(fig, height=280)
            st.markdown("##### Consommation du processus de l'API")
            cpu_now = prom_scalar(f"sum({CPU_RATE})")
            cpu_per_prediction = prom_scalar(
                # au moins 6 prédictions / min : sinon le travail de fond, divisé par presque rien, gonfle le chiffre
                f"sum({CPU_RATE}) / (sum(rate(scoring_predictions_total[1m])) > 0.1)"
            )
            memory = prom_scalar("sum(process_memory_usage_bytes)")
            threads = prom_scalar("sum(process_thread_count)")
            t1, t2, t3, t4 = st.columns(4)
            t1.metric("CPU (% d'un cœur)", "—" if cpu_now is None else f"{100 * cpu_now:.1f} %",
                      help="Moyenne sur la dernière minute. 100 % = un cœur occupé en continu.")
            t2.metric("CPU par prédiction", "—" if cpu_per_prediction is None else f"{1000 * cpu_per_prediction:.1f} ms",
                      help="Temps CPU consommé ÷ prédictions sur la dernière minute (moins de 6 prédictions / min : —).")
            t3.metric("Mémoire (RSS)", "—" if memory is None else f"{memory / 2**20:.0f} Mio")
            t4.metric("Threads", "—" if threads is None else f"{threads:.0f}")

            col_cpu, col_memory = st.columns(2)
            with col_cpu:
                st.markdown("##### CPU de l'API")
                cpu = prom_range(f"100 * {CPU_RATE}", minutes)
                fig = go.Figure()
                for mode, (mode_label, mode_color) in CPU_MODES.items():
                    part = cpu[cpu["type"] == mode] if "type" in cpu else cpu.iloc[0:0]
                    fig.add_scatter(x=part.time, y=part.value, mode="lines", name=mode_label, stackgroup="cpu",
                                    line=dict(color=C[mode_color], width=1.5),
                                    hovertemplate=f"%{{x|%H:%M:%S}}<br>{mode_label} %{{y:.1f}} %<extra></extra>")
                fig.update_layout(yaxis=dict(title="% d'un cœur", rangemode="tozero"))
                chart(fig, height=280)
            with col_memory:
                st.markdown("##### Mémoire de l'API (RSS)")
                rss = prom_range("sum(process_memory_usage_bytes) / 2^20", minutes)
                fig = go.Figure(go.Scatter(x=rss.time, y=rss.value, mode="lines",
                                           line=dict(color=C["s1"], width=2),
                                           hovertemplate="%{x|%H:%M:%S}<br>%{y:.0f} Mio<extra></extra>"))
                fig.update_layout(showlegend=False, yaxis=dict(title="Mio", rangemode="tozero"))
                chart(fig, height=280)
            st.caption(
                "100 % = un cœur de processeur occupé en continu. Utilisateur : calcul Python, pandas et "
                "CatBoost ; système : noyau (réseau, fichiers, SQLite). Le CPU par prédiction inclut le travail "
                "de fond de l'API (calcul de la dérive à chaque export des métriques)."
            )

            st.markdown("##### Temps d'exécution par fonction de l'API")
            timings = function_timings(minutes)
            if timings.empty:
                st.caption("Pas encore de mesure sur cette période : envoyer quelques prédictions.")
            else:
                ordered = timings.sort_values("moyenne_ms", ascending=True)  # la plus lente en haut
                fig = go.Figure()
                fig.add_bar(x=ordered.moyenne_ms, y=ordered.function, orientation="h", name="Moyenne",
                            marker_color=C["s1"], hovertemplate="%{y}<br>moyenne %{x:.2f} ms<extra></extra>")
                fig.add_bar(x=ordered.p95_ms, y=ordered.function, orientation="h", name="p95",
                            marker_color=C["s2"], hovertemplate="%{y}<br>p95 %{x:.2f} ms<extra></extra>")
                fig.update_layout(barmode="group", bargap=0.25, xaxis=dict(title="ms par appel", rangemode="tozero"))
                chart(fig, height=34 * len(ordered) + 120)
                total = timings["total_ms"].sum()
                st.dataframe(
                    timings.assign(part=timings["total_ms"] / total if total else 0.0)[
                        ["function", "appels", "moyenne_ms", "p95_ms", "total_ms", "part"]
                    ],
                    hide_index=True, width="stretch",
                    column_config={
                        "function": st.column_config.TextColumn("fonction"),
                        "appels": st.column_config.NumberColumn("appels (≈)", format="%d"),
                        "moyenne_ms": st.column_config.NumberColumn("moyenne (ms)", format="%.2f"),
                        "p95_ms": st.column_config.NumberColumn("p95 (ms)", format="%.2f"),
                        "total_ms": st.column_config.NumberColumn("temps total (ms)", format="%.0f"),
                        "part": st.column_config.ProgressColumn("part du temps mesuré", min_value=0, max_value=1,
                                                                format="percent"),
                    },
                )
                st.caption(
                    "Mesuré en continu par le décorateur @timed (OpenTelemetry). Les fonctions sont imbriquées : "
                    "_score_and_log inclut ScoringModel.predict_proba, qui inclut preprocess et "
                    "ScoringModel._catboost_predict. Le nombre d'appels est estimé par Prometheus (increase), "
                    "un peu sous-estimé juste après un démarrage. Pour le détail de toutes les fonctions "
                    "(pandas, CatBoost…) : "
                    "`uv run python scripts/profile_inference.py`."
                )

            if PROMETHEUS_AUTH:  # Prometheus hébergé (Grafana Cloud) : l'API lui envoie ses métriques en OTLP
                where = f" · tableaux de bord et alertes : {GRAFANA_URL}" if GRAFANA_URL else ""
                st.caption(
                    f"Source : Prometheus hébergé par Grafana Cloud{where}. L'API envoie ses mesures toutes "
                    "les 15 s (sauf quand le service gratuit est en veille) ; les débits sont lissés sur 1 à 5 min."
                )
            else:
                st.caption(
                    f"Source : Prometheus ({PROMETHEUS_PUBLIC_URL}) · alertes de dérive (PSI > 0,25 pendant "
                    f"5 min) sur {PROMETHEUS_PUBLIC_URL}/alerts. L'API envoie ses mesures toutes les 15 s et "
                    "Prometheus les relève toutes les 15 s : ces graphes peuvent avoir jusqu'à 30 s de retard sur "
                    "le journal, et les débits sont lissés sur 1 à 5 min."
                )

        st.divider()
        st.markdown("#### Dernières prédictions")
        st.dataframe(
            logs[["timestamp", "client_id", "source", "score", "décision", "latency_ms", "n_missing", "model_version"]],
            hide_index=True, width="stretch", height=300,
            column_config={
                "timestamp": st.column_config.DatetimeColumn("horodatage", format="DD/MM HH:mm:ss"),
                "score": st.column_config.ProgressColumn("score", min_value=0, max_value=1, format="percent"),
                "latency_ms": st.column_config.NumberColumn("latence (ms)", format="%.1f"),
                "n_missing": st.column_config.NumberColumn("variables manquantes"),
            },
        )


# --------------------------------------------------------------------------- onglet Modèle

with tab_model:
    st.subheader(f"{model_info['model_name']} · version {model_info['model_version']} (@{model_info['alias']})")
    metrics = model_info["metrics"]
    a, b, c, d = st.columns(4)
    a.metric("ROC AUC (CV 5 plis)", f"{metrics.get('valid_auc_oof', float('nan')):.3f}")
    b.metric("Recall au seuil", pct(metrics.get("recall_at_threshold")))
    c.metric("Précision au seuil", pct(metrics.get("precision_at_threshold")))
    d.metric("Écart train / validation", f"{metrics.get('overfit_gap', float('nan')):.3f}")
    st.caption(
        f"Run d'évaluation MLflow `{model_info['source_run_id']}` · run d'enregistrement "
        f"`{model_info['registry_run_id']}` · exporté le {model_info['exported_at']} · "
        f"{model_info['n_features']} features."
    )

    st.markdown("##### Importance globale des variables")
    importance = pd.DataFrame(model_info["global_importance"])
    importance["libellé"] = importance.feature.map(label)
    fig = go.Figure(go.Bar(
        x=importance.importance, y=importance["libellé"], orientation="h", marker_color=C["s1"],
        hovertemplate="%{y}<br>importance : %{x:.2f}<extra></extra>",
    ))
    fig.update_layout(yaxis=dict(autorange="reversed"),
                      xaxis_title="Importance (PredictionValuesChange)", bargap=0.25, showlegend=False)
    chart(fig, height=40 * len(importance) + 100)

    col_params, col_metrics = st.columns(2)
    with col_params:
        st.markdown("#### Hyperparamètres")
        st.dataframe(pd.DataFrame(model_info["params"].items(), columns=["paramètre", "valeur"]),
                     hide_index=True, width="stretch")
    with col_metrics:
        st.markdown("#### Métriques MLflow")
        st.dataframe(pd.DataFrame(metrics.items(), columns=["métrique", "valeur"]),
                     hide_index=True, width="stretch")
