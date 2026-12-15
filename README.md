# Confirmez vos compétences en MLOps — Partie 2 · Home Credit Default Risk

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![uv](https://img.shields.io/badge/package%20manager-uv-DE5FE9)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-4.7-9ACD32)
![XGBoost](https://img.shields.io/badge/XGBoost-3.4-EB0F00)
![CatBoost](https://img.shields.io/badge/CatBoost-1.2-FFCC00)
![SHAP](https://img.shields.io/badge/SHAP-explainability-1F77B4)
![MLflow](https://img.shields.io/badge/MLflow-tracking-0194E2?logo=mlflow&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-FF4B4B?logo=streamlit&logoColor=white)
![Pydantic](https://img.shields.io/badge/Pydantic-v2-E92063?logo=pydantic&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-compose-2496ED?logo=docker&logoColor=white)
![OpenTelemetry](https://img.shields.io/badge/OpenTelemetry-metrics-425CC7?logo=opentelemetry&logoColor=white)
![Prometheus](https://img.shields.io/badge/Prometheus-alertes-E6522C?logo=prometheus&logoColor=white)
![Grafana Cloud](https://img.shields.io/badge/Grafana%20Cloud-m%C3%A9triques-F46800?logo=grafana&logoColor=white)
![Render](https://img.shields.io/badge/Render-d%C3%A9ploiement-46E3B7?logo=render&logoColor=white)
[![CI/CD](https://github.com/valerianbar/Confirmez_vos_competences_en_MLOps_Partie_2_6_11_2026/actions/workflows/ci-cd.yml/badge.svg)](https://github.com/valerianbar/Confirmez_vos_competences_en_MLOps_Partie_2_6_11_2026/actions/workflows/ci-cd.yml)

Projet du parcours **OpenClassrooms — Confirmez vos compétences en MLOps (Partie 2)**.
Chaîne de *machine learning* complète sur les données
**[Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk)** :
de l'analyse exploratoire au **suivi d'expériences (MLflow)**, à l'**optimisation
des hyperparamètres** et au **choix d'un seuil de décision métier** (partie 1), puis
la **mise à disposition du modèle** : **API FastAPI** (entrées validées par **Pydantic**),
**dashboard Streamlit**, **monitoring et dérive des données** (PSI, **OpenTelemetry**,
**Prometheus**), **images Docker**, **CI/CD GitHub Actions** et **déploiement sur Render**
avec télémétrie dans **Grafana Cloud** (partie 2).

- API : https://confirmez-vos-competences-en-mlops.onrender.com/docs
- Dashboard : https://home-credit-dashboard.onrender.com

(offre gratuite : premier chargement ~1 min si le service dormait)

---

## Problème

Prédire si un client remboursera son prêt ou fera **défaut**, à partir de sa
demande de crédit.

- **Type** : classification binaire supervisée (`TARGET = 0` remboursé · `TARGET = 1` défaut).
- **Classes déséquilibrées** : ~92 % remboursent, ~8 % font défaut.
- **Sortie** : une **probabilité** de défaut, convertie en décision via un **seuil**.

## Pipeline

Tout est dans [`start-here-a-gentle-introduction.ipynb`](start-here-a-gentle-introduction.ipynb) :

1. **EDA** — cible, valeurs manquantes, anomalies, corrélations.
2. **Préparation** — encodage (label / one-hot), imputation, mise à l'échelle, alignement train/test.
3. **Feature engineering** — ratios métier + features polynomiales.
4. **Comparaison de modèles** — protocole unifié (K-Fold, ROC AUC out-of-fold).
5. **Interprétabilité** — analyse **SHAP** (globale + locale).
6. **Suivi d'expériences** — **MLflow** (paramètres, métriques, graphiques).
7. **Optimisation des hyperparamètres** — **GridSearchCV** sur les 3 boosters.
8. **Décision métier** — choix du **seuil** sur la classe minoritaire (recall / coût).

##  Modèles comparés

Évalués avec le **même protocole** (K-Fold 5 plis, `random_state=50`, ROC AUC
out-of-fold, déséquilibre géré par pondération « balanced ») via `run_cv_model(...)`.

| Modèle | Famille | ROC AUC OOF (indicatif) |
|---|---|---|
| Régression logistique | Linéaire | ≈ 0.67 |
| Random Forest | Bagging | ≈ 0.68 |
| **LightGBM** | Gradient boosting | ≈ 0.76 |
| **XGBoost** | Gradient boosting | ≈ 0.76 |
| **CatBoost** | Gradient boosting | ≈ 0.76 |

---

## Métriques

Le suivi MLflow enregistre, pour chaque modèle, deux familles de métriques.

### Métriques de classement (qualité du modèle)

| Métrique | Définition | Lecture |
|---|---|---|
| `valid_auc_oof` | ROC AUC sur les prédictions **out-of-fold** (chaque ligne prédite par un modèle qui ne l'a pas vue) | **métrique de référence** : le plus haut gagne (0.5 = hasard, 1 = parfait) |
| `train_auc` | ROC AUC sur les données d'entraînement | toujours optimiste ; sert seulement de comparaison |
| `overfit_gap` | `train_auc − valid_auc_oof` | **surapprentissage** : plus c'est petit, mieux le modèle généralise |
| `best_cv_roc_auc` | ROC AUC du meilleur réglage GridSearch (CV 3 plis, sous-échantillon) | interne au tuning — **non comparable** au `valid_auc_oof` (protocole/taille différents) |

> **ROC AUC** = qualité du **classement** des probabilités, indépendante du seuil.
> On l'utilise car l'accuracy est trompeuse sur des classes déséquilibrées.

### Métriques de décision (au seuil métier)

Une fois un **seuil** choisi, on compte les erreurs via la matrice de confusion :
**FN** = défaut manqué (prêt accordé à tort), **FP** = bon client refusé.

| Métrique | Définition | Lecture |
|---|---|---|
| `threshold_cost` | seuil retenu (minimise le coût métier) | au-dessus → refus, en-dessous → accord |
| `recall_at_threshold` | `TP / (TP + FN)` | **% de défauts attrapés** (clé sur la classe minoritaire) |
| `precision_at_threshold` | `TP / (TP + FP)` | parmi les « défauts » prédits, % de vrais |
| `f2_at_threshold` | F-score pondérant le **recall** 4× la précision (β = 2) | favorise la détection des défauts |
| `cost_at_threshold` | `cost_fn × FN + cost_fp × FP` | **coût métier total** minimisé |

> Le coût se règle via `cost_fn` (défaut manqué, défaut = 10) et `cost_fp`
> (bon client refusé, défaut = 1). Plus le ratio est élevé, plus le seuil baisse
> (on refuse plus large pour attraper les défauts).

## 🔍 Interprétabilité (SHAP)

`TreeExplainer` décompose chaque prédiction en contributions additives :

- **Global** (bar / beeswarm) : `EXT_SOURCE_1/2/3` dominent largement.
- **Local** (waterfall) : explique *pourquoi* un dossier précis est jugé risqué.

## Suivi d'expériences (MLflow)

Backend **SQLite**. Chaque modèle est journalisé dans **un run unifié** (`*_final`)
contenant **les mêmes métriques et graphiques pour tous**, donc directement comparables :

- **Paramètres** : modèle, hyperparamètres optimisés, coûts métier.
- **Métriques** : les 9 métriques ci-dessus (classement + décision).
- **Artefacts (PNG)** : `threshold_curves_<model>.png` (Precision-Recall, métriques
  selon le seuil, coût métier) et `feature_importances_<model>.png`.

Lancer l'interface :

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
# puis http://127.0.0.1:5001  (experience "home_credit_default_risk", runs *_final)
```

> **macOS :** le port 5000 est occupé par le récepteur AirPlay. `http://localhost:5000`
> renvoie alors une erreur **403** d'AirPlay au lieu de MLflow : d'où `--port 5001`
> (ou ouvrir `http://127.0.0.1:5000`). Dans l'interface, choisir l'onglet
> **Model training** (et non *GenAI*) pour voir les runs et le Model Registry.

## 🛠️ Optimisation des hyperparamètres (GridSearchCV)

`GridSearchCV` (scoring `roc_auc`, CV stratifiée) sur les 3 boosters, sur un
**sous-échantillon** pour rester rapide. Les meilleurs hyperparamètres sont ensuite
**réévalués en CV complète** sur toutes les données dans le run `*_final`.

| Modèle | Hyperparamètres réglés |
|---|---|
| LightGBM | `num_leaves`, `learning_rate`, `n_estimators` |
| XGBoost | `max_depth`, `learning_rate`, `n_estimators` |
| CatBoost | `depth`, `learning_rate`, `iterations` |

## 🎚️ Choix du seuil de décision (métier)

Sur les probabilités **out-of-fold**, on choisit le seuil sur la classe
minoritaire (`TARGET = 1`) : courbe Precision-Recall, courbes Precision / Recall /
F2 selon le seuil, **courbe de coût métier** → seuil coût-optimal et seuil F2-optimal,
avec un tableau comparatif (défauts détectés / manqués, bons clients refusés).

## API de scoring (FastAPI)

L'API sert le modèle **CatBoost `home_credit_default_cat@champion`** du Model Registry,
avec son **seuil métier (0.52)**. Elle ne dépend pas de MLflow au runtime : le modèle est
d'abord exporté vers `artifacts/`.

```
MLflow Registry (@champion) ──export_model.py──► artifacts/ ──► API FastAPI ──► Dashboard Streamlit
                                                                     │                  ▲
                                                                     ├──► logs/predictions.db (journal + dérive)
                                                                     └──OTLP──► OTel Collector ──► Prometheus
```

**1. Exporter le modèle** (à refaire après chaque nouvelle version `champion`) :

```bash
uv run python scripts/export_model.py
```

Produit `artifacts/model/model.cbm` + `metadata.json` (version, seuil, métriques, schéma
des 242 features), `artifacts/clients.parquet` (48 744 demandes de `application_test.csv`)
et `artifacts/reference.parquet` (20 000 clients d'entraînement scorés, référence pour la
comparaison et la dérive).

**2. Lancer l'API** puis ouvrir la documentation interactive sur http://127.0.0.1:8000/docs :

```bash
uv run uvicorn api.main:app --reload
```

| Méthode | Route | Rôle |
|---|---|---|
| GET | `/health` | état du service, version du modèle |
| GET | `/model` | carte du modèle : seuil, métriques MLflow, importance globale |
| GET | `/clients` · `/clients/{id}` | liste / variables brutes d'un client |
| GET | `/clients/{id}/predict` | score + décision pour un client connu |
| POST | `/predict` | score + décision pour une demande brute (JSON) |
| GET | `/clients/{id}/explain` · POST `/explain` | contributions SHAP regroupées par variable |
| GET | `/population/{variable}` | distribution d'une variable (remboursé / défaut) |
| GET | `/monitoring/summary` | volume, taux de refus, latence, dérive du score (PSI) |
| GET | `/monitoring/drift` | dérive (PSI) des 20 variables suivies et du score, sur les 500 dernières prédictions |
| GET | `/monitoring/drift/{variable}` | répartition d'une variable suivie : référence vs production |
| GET · DELETE | `/monitoring/predictions` | journal des prédictions |

Exemple :

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
  -d '{"features": {"CODE_GENDER": "F", "AMT_INCOME_TOTAL": 135000, "AMT_CREDIT": 568800,
       "DAYS_BIRTH": -19241, "EXT_SOURCE_2": 0.79, "EXT_SOURCE_3": 0.16}}'
```

```json
{"score": 0.375, "threshold": 0.52, "decision": "accordé", "refused": false, "model_version": "2", "n_missing": 114, ...}
```

Le **préprocessing** ([`api/preprocessing.py`](api/preprocessing.py)) reproduit exactement celui
du notebook (anomalie `DAYS_EMPLOYED`, `|DAYS_BIRTH|`, one-hot, alignement) : un test vérifie
qu'il redonne l'exemple d'entrée enregistré dans MLflow et les mêmes probabilités que le
modèle du registry.

### Validation des entrées (Pydantic)

Le schéma d'une demande (`CreditApplication`, [`api/schemas.py`](api/schemas.py)) est **généré à
partir de `metadata.json`** : un champ par variable brute du modèle (120), toujours aligné
sur la version exportée. Toutes les variables sont facultatives (absente = manquante),
mais celles qui sont fournies sont contrôlées :

| Règle | Exemple rejeté |
|---|---|
| variable inconnue (`extra="forbid"`) | `{"FOO": 1}` |
| type strict (pas de conversion implicite) | `"AMT_CREDIT": "500000"`, `"CODE_GENDER": 1` |
| bornes métier | `EXT_SOURCE_* ∉ [0, 1]`, `AMT_* < 0`, `DAYS_BIRTH > 0`, `FLAG_* ∉ [0, 1]`, `HOUR_APPR_PROCESS_START > 23` |
| `DAYS_EMPLOYED` positif (sauf la valeur sentinelle 365243 du jeu de données) | `"DAYS_EMPLOYED": 120` |
| valeurs non finies | `NaN`, `Infinity` |

Une entrée invalide renvoie une **422** qui liste **toutes** les erreurs avec leur chemin
(`features → EXT_SOURCE_2`). Une modalité catégorielle inconnue (ex. `CODE_GENDER = "X"`)
est acceptée mais traitée comme manquante, avec un avertissement dans `warnings`. Les
réponses de l'API sont elles aussi décrites par des modèles Pydantic (visibles dans `/docs`).

## 📊 Dashboard (Streamlit)

```bash
uv run streamlit run dashboard/app.py      # http://localhost:8501 (l'API doit tourner)
# avec l'historique Prometheus de docker compose : PROMETHEUS_URL=http://127.0.0.1:9090 uv run streamlit run dashboard/app.py
```

Le dashboard interroge l'API (variable `API_URL`, par défaut `http://127.0.0.1:8000`) et, pour
l'historique des métriques, Prometheus (`PROMETHEUS_URL`, facultatif) :

- **Client** : probabilité de défaut, décision par rapport au seuil, profil, et explication
  SHAP (les variables qui augmentent ou diminuent le risque).
- **Comparaison** : position du client dans la distribution des clients remboursés / en défaut.
- **Simulation** : modifier revenu, crédit, âge, scores externes… et recalculer le score.
- **Monitoring** : prédictions servies, taux de refus, latence, **dérive du score et des
  variables d'entrée (PSI)** par rapport à la référence d'entraînement, et historique des
  métriques lu dans Prometheus, local ou Grafana Cloud (voir [Dérive et observabilité](#-dérive-et-observabilité-opentelemetry)).
- **Modèle** : version, métriques MLflow, importance globale des variables.

> **Port 8000 déjà occupé ?** (par exemple par un conteneur Docker : `docker ps`, `lsof -i :8000`)
> Sur macOS, `localhost` peut alors pointer vers l'autre service (IPv6) au lieu de l'API.
> Lancez l'API sur un autre port et indiquez-le au dashboard :
>
> ```bash
> uv run uvicorn api.main:app --port 8001
> API_URL=http://127.0.0.1:8001 uv run streamlit run dashboard/app.py
> ```

Pour alimenter le monitoring (et provoquer une dérive avec `--drift`) :

```bash
uv run python scripts/simulate_traffic.py --n 300
uv run python scripts/simulate_traffic.py --n 300 --drift 0.4 --delay 0.25   # scores externes -40 %, étalé dans le temps
```

## 🌊 Dérive et observabilité (OpenTelemetry)

```
En local (docker compose) :
API FastAPI ──OTLP/HTTP──► OpenTelemetry Collector ──► Prometheus ──► Dashboard Streamlit (historique)
   │  métriques métier + HTTP                               └──► alertes de dérive (/alerts)
   └──► journal SQLite (variables suivies) ──► PSI par variable ──► Dashboard (instantané)

En ligne (Render) :
API FastAPI ──OTLP/HTTP──► Grafana Cloud (Prometheus hébergé) ──PromQL──► Dashboard Streamlit (historique)
```

**Dérive des données** ([`api/drift.py`](api/drift.py)) : l'API journalise les **20 variables les
plus importantes** du modèle (et seulement elles : minimisation des données personnelles), puis
calcule le **PSI** de chacune entre la référence d'entraînement (`reference.parquet`) et les
**500 dernières prédictions** :

- variable numérique : déciles de la référence ; catégorielle ou drapeau 0/1 : une classe par
  modalité fréquente (≥ 2 %), plus « autre » pour les modalités rares ou jamais vues ;
- les **valeurs manquantes** forment une classe : leur hausse est une dérive ;
- une classe vide d'un seul côté compte pour une demi-observation (et non un plancher fixe du
  type 1e-6, qui fait exploser le PSI dès qu'une modalité manque dans un petit échantillon).

Lecture : < 0,1 stable · 0,1 à 0,25 dérive modérée · > 0,25 dérive forte. Sous ~500 prédictions,
le bruit d'échantillonnage peut à lui seul atteindre 0,1. Même sans dérive simulée, les clients
de `application_test` diffèrent de l'entraînement sur `NAME_CONTRACT_TYPE` (≈ 1 % de crédits
renouvelables contre 9,9 % dans la référence, PSI ≈ 0,22) : c'est une vraie dérive du jeu de test.
Sur Render, l'échantillon de démonstration en compte encore moins (0,5 %) : le PSI de cette
variable y dépasse souvent 0,25, alors que celui du score reste sous 0,1.

**OpenTelemetry** ([`api/telemetry.py`](api/telemetry.py)) : l'API publie ses métriques en OTLP
vers un **OpenTelemetry Collector**, qui les expose à **Prometheus** (en local), ou directement
vers **Grafana Cloud** (sur Render, voir [Déploiement](#️-déploiement-render)). Les noms Prometheus
sont les mêmes dans les deux cas :

| Métrique OpenTelemetry | Nom Prometheus | Contenu |
|---|---|---|
| `scoring.predictions` | `scoring_predictions_total{decision, source, model_version}` | prédictions servies |
| `scoring.score` | `scoring_score_bucket` | distribution des scores (pas de 5 %) |
| `scoring.inference.duration` | `scoring_inference_duration_milliseconds_bucket` | latence d'inférence |
| `scoring.drift.psi` | `scoring_drift_psi{feature}` | PSI de chaque variable suivie |
| `scoring.drift.score_psi` | `scoring_drift_score_psi` | PSI du score |
| `scoring.drift.window` | `scoring_drift_window` | taille de la fenêtre de calcul |
| `scoring.function.duration` | `scoring_function_duration_milliseconds_bucket{function}` | temps d'exécution de chaque fonction du projet (`@timed`) |
| *(FastAPI natif)* | `http_server_request_duration_seconds_bucket{http_route, …}` | durée des requêtes par route |
| `process.cpu.time` | `process_cpu_time_seconds_total{type="user"\|"system"}` | temps CPU du processus de l'API ; `rate(...)` = cœurs occupés |
| `process.cpu.utilization` | `process_cpu_utilization_ratio` | part de **tous** les cœurs de la machine |
| `process.memory.usage` | `process_memory_usage_bytes` | mémoire physique (RSS) |
| `process.thread.count` | `process_thread_count` | nombre de threads |

L'export n'est actif que si `OTEL_EXPORTER_OTLP_ENDPOINT` est défini (`docker compose` : vers le
Collector ; Render : vers Grafana Cloud) : lancée seule, en test et en CI, l'API n'exporte rien. Les métriques HTTP
viennent de l'instrumentation OpenTelemetry **native** de FastAPI (`FastAPI(telemetry=...)`), et
la consommation CPU / mémoire de l'instrumentation standard `opentelemetry-instrumentation-system-metrics`
(psutil), limitée au processus de l'API. Pas de métrique GPU : CatBoost prédit sur CPU, et Docker
Desktop sur Mac ne donne pas accès au GPU.

```text
100 * sum by (type) (rate(process_cpu_time_seconds_total[1m]))                                    # CPU, % d'un cœur
sum(rate(process_cpu_time_seconds_total[1m])) / sum(rate(scoring_predictions_total[1m])) * 1000   # ms CPU par prédiction
```

**Alertes** ([`observability/alerts.yml`](observability/alerts.yml)) : `DeriveForteVariable`
(PSI > 0,25 pendant 5 min), `DeriveDuScore` et `DeriveModereeVariable`, visibles sur
http://127.0.0.1:9090/alerts. Elles ne tournent que dans le Prometheus local : pas encore
d'alerte dans Grafana Cloud.

**Dashboard** (onglet Monitoring) : nombre de variables stables / en dérive, **PSI par variable**,
**distribution référence vs production** d'une variable au choix, et historique Prometheus :
**PSI dans le temps** (score + 3 variables), **prédictions par minute** par décision et
**latence p95**, **CPU et mémoire de l'API** (avec le coût CPU d'une prédiction) et temps
d'exécution par fonction. Sans Prometheus configuré (`PROMETHEUS_URL` absent), cette dernière
partie affiche un message et le reste du dashboard fonctionne ; si Prometheus est injoignable ou
refuse les identifiants, le message dit quelle variable vérifier.

### Temps d'exécution de chaque fonction

Deux niveaux complémentaires :

| | En continu (production) | Ponctuel (profilage) |
|---|---|---|
| Outil | décorateur `@timed` ([`api/timing.py`](api/timing.py)) → OpenTelemetry → Prometheus | cProfile ([`scripts/profile_inference.py`](scripts/profile_inference.py)) |
| Fonctions | les 15 fonctions clés de l'API (préprocessing, CatBoost, SHAP, journal, dérive…) | **toutes** les fonctions appelées, y compris pandas, CatBoost et Pydantic |
| Coût | ~1 µs par appel | ralentit fortement l'exécution (×2 environ) : jamais dans l'API |
| Où le lire | dashboard (Monitoring → *Temps d'exécution par fonction*) et PromQL | terminal, ou `uvx snakeviz logs/profile_inference.prof` |

```bash
uv run python scripts/profile_inference.py --n 300 --explain   # rejoue POST /predict + /explain sur de vrais clients
```

Dans Prometheus, temps moyen et p95 par fonction sur 5 minutes :

```text
sum by (function) (rate(scoring_function_duration_milliseconds_sum[5m])) / sum by (function) (rate(scoring_function_duration_milliseconds_count[5m]))
histogram_quantile(0.95, sum by (le, function) (rate(scoring_function_duration_milliseconds_bucket[5m])))
```

Premier enseignement du profilage : **le préprocessing représente environ 75 % du temps d'une
prédiction**, contre environ 11 % pour l'inférence CatBoost. L'encodage one-hot y est fait colonne par
colonne (plus de 1 400 accès pandas à des chaînes Arrow par prédiction) : c'est la première
optimisation à faire si la latence devient un enjeu.

Démonstration complète :

```bash
docker compose up --build
uv run python scripts/simulate_traffic.py --n 400 --delay 0.25              # trafic normal
uv run python scripts/simulate_traffic.py --n 350 --drift 0.4 --delay 0.25  # dérive des EXT_SOURCE
# Dashboard : http://127.0.0.1:8501 (Monitoring) · Prometheus : http://127.0.0.1:9090
```

## ✅ Tests

```bash
uv run pytest
```

79 tests :

- `test_preprocessing.py` : préprocessing identique au notebook, non-régression des prédictions ;
- `test_schemas.py` : schéma Pydantic aligné sur le modèle, cas valides et invalides
  (types, bornes, variables inconnues), les 48 744 vrais clients acceptés ;
- `test_api.py` : toutes les routes, réponses validées par les modèles Pydantic, erreurs 422,
  additivité SHAP, monitoring (une requête rejetée n'est pas journalisée) ;
- `test_monitoring.py` : journal SQLite et PSI du score ;
- `test_drift.py` : classes apprises sur la référence, PSI par comptages, détection d'un décalage
  et d'une hausse des valeurs manquantes, migration d'un ancien journal ;
- `test_telemetry.py` : métriques OpenTelemetry lues en mémoire (`InMemoryMetricReader`),
  export désactivé sans Collector, temps d'exécution par fonction (`@timed`), CPU et mémoire du
  processus ;
- `test_profiling.py` : le script cProfile voit chaque étape d'une prédiction ;
- `test_demo_data.py` : repli sur l'échantillon de démonstration, échantillon cohérent avec le
  modèle exporté (scores de la référence) ;
- `test_dashboard.py` : dashboard Streamlit (`AppTest`) face à une vraie API, avec et sans base
  clients, identifiant inconnu (aucun plantage, Monitoring et Modèle restent affichés) ;
  historique Prometheus absent, injoignable ou hébergé avec authentification (faux Grafana Cloud).

## 🐳 Docker

Deux images, construites avec **uv** à partir du `uv.lock` (dépendances figées), exécutées
avec un utilisateur non root et dotées d'un `HEALTHCHECK` :

| Image | Dockerfile | Contenu |
|---|---|---|
| API | [`Dockerfile`](Dockerfile) | `api/` + `artifacts/model/` + échantillon `artifacts/demo/` + dépendances de l'API uniquement (sans MLflow, Streamlit ni notebook) |
| Dashboard | [`dashboard/Dockerfile`](dashboard/Dockerfile) | `dashboard/app.py` + groupe `dashboard` (sans le modèle : il interroge l'API) |

Tout lancer (après `scripts/export_model.py`, pour les données clients) :

```bash
docker compose up --build
# API -> http://127.0.0.1:8000/docs · Dashboard -> http://127.0.0.1:8501 · Prometheus -> http://127.0.0.1:9090
```

`docker compose` démarre aussi l'**OpenTelemetry Collector** et **Prometheus** (configurations
dans [`observability/`](observability/)).

La base complète (`artifacts/*.parquet`) n'est pas dans l'image : `docker compose` la monte en
lecture seule, et le journal des prédictions est conservé dans un volume. L'image embarque à la
place un **échantillon de démonstration** (`artifacts/demo/`, 2 000 clients), utilisé
automatiquement quand la base complète n'est pas montée : c'est le cas sur Render.
Ports modifiables : `API_PORT=8001 DASHBOARD_PORT=8502 PROMETHEUS_PORT=9091 docker compose up`.

Image de l'API seule, puis test de fumée (santé, base clients, prédiction, rejet 422) :

```bash
docker build -t home-credit-scoring-api .
docker run -d -p 8000:8000 home-credit-scoring-api
scripts/smoke_test.sh http://127.0.0.1:8000
```

> L'image de l'API pèse ~1,5 Go, surtout à cause de CatBoost et des dépendances qu'il impose
> (scipy, matplotlib, plotly). Exporter le modèle en ONNX permettrait de l'alléger.

## ☁️ Déploiement (Render)

L'API et le dashboard sont déployés sur [Render](https://render.com) : deux *Web Services* Docker
construits depuis ce dépôt, redéployés automatiquement à chaque push sur `main`.

- API : https://confirmez-vos-competences-en-mlops.onrender.com/docs
- Dashboard : https://home-credit-dashboard.onrender.com

| Service | Dockerfile Path | Health Check Path | Variables d'environnement |
|---|---|---|---|
| API | `./Dockerfile` | `/health` | `PORT=8000` (+ télémétrie, voir plus bas) |
| Dashboard | `dashboard/Dockerfile` (contexte `.`) | `/_stcore/health` | `PORT=8501`, `API_URL=<adresse de l'API>` (+ historique, voir plus bas) |

Un push sur `main` redéploie le code ; un changement de variable d'environnement ne s'applique
qu'avec **Save and deploy** dans Render.

**Données.** La base complète n'est pas versionnée : l'API déployée sert l'**échantillon de
démonstration** versionné dans [`artifacts/demo/`](artifacts/demo/) (2 000 clients, dont le
100001, et 5 000 lignes de référence pour la dérive, ~1 Mo). Il est tiré au hasard (graine fixe)
par [`scripts/make_demo_data.py`](scripts/make_demo_data.py), relancé par `export_model.py` à
chaque export pour que les scores de la référence suivent le modèle ; un test le vérifie.

**Offre gratuite** (0,1 CPU, 512 Mo), mesurée en local avec les mêmes limites
(`docker run --cpus=0.1 --memory=512m`) :

| | API | Dashboard |
|---|---|---|
| Mémoire | ~175 Mio (contre ~450 Mio avec les 48 744 clients) | ~125 Mio |
| Démarrage | ~40 s | ~30 s |
| Latence | ~0,3 s par prédiction, ~1,2 s avec l'explication SHAP | |

Le service s'endort après 15 min sans trafic (réveil : ~1 min) et son disque est temporaire : le
journal des prédictions (monitoring, dérive) repart de zéro à chaque redéploiement.

**Télémétrie : Grafana Cloud.** Pas de Collector ni de Prometheus sur Render : l'API envoie ses
métriques OpenTelemetry directement à [Grafana Cloud](https://grafana.com/products/cloud/)
(Prometheus hébergé, OTLP/HTTP), où elles se consultent dans *Explore*. Le dashboard Streamlit
relit le même historique avec un jeton en lecture. Deux jetons distincts : l'un en écriture pour
l'API, l'autre en lecture pour le dashboard. Les jetons ne sont que dans les
variables Render, jamais dans le dépôt ; seules des métriques agrégées partent (aucune donnée client).

| Service | Variable | Valeur |
|---|---|---|
| API | `OTEL_EXPORTER_OTLP_ENDPOINT` | `https://otlp-gateway-prod-<région>.grafana.net/otlp` (Grafana Cloud → *OpenTelemetry* → *View connection details*) |
| API | `OTEL_EXPORTER_OTLP_PROTOCOL` | `http/protobuf` |
| API | `OTEL_EXPORTER_OTLP_HEADERS` | `Authorization=Basic <…>` (jeton `metrics:write`, généré sur la même page) |
| API | `OTEL_SERVICE_NAME`, `OTEL_METRIC_EXPORT_INTERVAL` | `scoring-api`, `15000` |
| Dashboard | `PROMETHEUS_URL` | `https://prometheus-prod-<…>.grafana.net/api/prom` (grafana.com → stack → *Prometheus* → *Details*, sans `/push` ; pas l'adresse `.internal.grafana.net` de la source de données) |
| Dashboard | `PROMETHEUS_USER` | identifiant (*User*) de l'instance Prometheus, affiché sur la même page (différent de l'identifiant de stack utilisé par l'OTLP) |
| Dashboard | `PROMETHEUS_TOKEN` | jeton `glc_…` d'une *access policy* dédiée avec le seul droit `metrics:read` (le jeton de l'API, en écriture, est refusé : *invalid scope*) |
| Dashboard | `GRAFANA_URL` (facultatif) | `https://<stack>.grafana.net`, lien affiché sous les graphes |

Sans ces variables, l'API désactive sa télémétrie et le dashboard affiche « Historique non
configuré sur ce déploiement » pour cette partie. Quand le service gratuit est en veille, il
n'envoie rien : l'historique a des trous. En local, `docker compose` garde son propre Collector,
Prometheus et ses alertes.

## 🔁 CI/CD (GitHub Actions)

Le workflow [`.github/workflows/ci-cd.yml`](.github/workflows/ci-cd.yml) s'exécute à chaque
push et pull request :

1. **Tests** : `uv sync --frozen` (dépendances de l'API et du dashboard + pytest) puis `pytest`.
2. **Image API** : build Docker, démarrage du conteneur et [`scripts/smoke_test.sh`](scripts/smoke_test.sh)
   (dont la base clients embarquée : sans elle, le dashboard déployé serait inutilisable).
3. **Image dashboard** : build Docker et vérification que Streamlit démarre.

Les images ne sont construites que si les tests passent. Sur un **push sur `main`**, elles sont
publiées sur **GitHub Container Registry** (`ghcr.io/<owner>/<repo>/api` et `.../dashboard`,
tags `latest` et `sha-<commit>`), sans secret à configurer (`GITHUB_TOKEN`).

## 🗂️ Structure

```
.
├── start-here-a-gentle-introduction.ipynb   # notebook principal (EDA → modèles → SHAP → MLflow → tuning → seuil)
├── api/                                      # API FastAPI
│   ├── main.py                               #   routes
│   ├── preprocessing.py                      #   préprocessing identique au notebook
│   ├── model.py                              #   chargement du modèle, prédiction, SHAP
│   ├── monitoring.py                         #   journal SQLite des prédictions + PSI
│   ├── drift.py                              #   dérive des variables d'entrée (PSI par variable)
│   ├── telemetry.py                          #   métriques OpenTelemetry
│   ├── timing.py                             #   @timed : temps d'exécution de chaque fonction
│   ├── schemas.py                            #   schémas Pydantic (entrées générées depuis metadata.json)
│   └── config.py                             #   chemins configurables par variables d'environnement
├── dashboard/
│   ├── app.py                                # dashboard Streamlit (client de l'API)
│   └── Dockerfile                            # image du dashboard
├── scripts/
│   ├── export_model.py                       # registry MLflow (@champion) -> artifacts/
│   ├── make_demo_data.py                     # échantillon de démonstration -> artifacts/demo/
│   ├── simulate_traffic.py                   # génère du trafic pour le monitoring
│   ├── profile_inference.py                  # profilage cProfile d'une prédiction
│   └── smoke_test.sh                         # test de fumée d'une API déployée
├── artifacts/model/                          # modèle exporté + metadata.json (versionnés)
├── artifacts/*.parquet                       # clients + référence (générés, non versionnés)
├── artifacts/demo/                           # échantillon de démonstration (versionné, image Docker)
├── tests/                                    # pytest (+ fixtures)
├── Dockerfile · .dockerignore                # image de l'API
├── docker-compose.yml                        # API + dashboard + Collector + Prometheus
├── observability/                            # config OpenTelemetry Collector, Prometheus, alertes
├── .github/workflows/ci-cd.yml               # CI/CD GitHub Actions
├── input/                                    # données Kaggle (non versionnées)
├── *.csv                                     # fichiers de soumission générés
├── mlflow.db / mlruns/                       # tracking MLflow (non versionnés)
├── pyproject.toml · uv.lock                  # dépendances (uv, par groupes)
└── README.md
```

## ⚙️ Installation

Prérequis : **Python 3.13** et **[uv](https://docs.astral.sh/uv/)**.

```bash
uv sync
```

Les dépendances sont séparées en groupes dans `pyproject.toml` : celles du projet suffisent
à l'API, et `uv sync` ajoute par défaut les groupes `dashboard`, `training` (notebook, MLflow,
LightGBM, XGBoost…) et `dev` (pytest). Les images Docker et la CI n'installent que le
nécessaire, par exemple `uv sync --no-default-groups --group dev` pour l'API et ses tests.

**Données** (non versionnées, volumineuses) : télécharger depuis
[Home Credit Default Risk — Data](https://www.kaggle.com/c/home-credit-default-risk/data)
et placer les fichiers dans `input/` (`application_train.csv`, `application_test.csv`, …).

## ▶️ Utilisation

```bash
uv run jupyter lab      # ouvrir et exécuter le notebook de haut en bas
```

Le notebook produit les fichiers de soumission Kaggle, enregistre les runs dans
MLflow et génère les graphiques d'analyse. Ensuite : `scripts/export_model.py`, puis
l'API et le dashboard (voir plus haut).

## 🛣️ Roadmap

- [x] EDA, préparation des données et feature engineering
- [x] Baseline (régression logistique) et Random Forest
- [x] Comparaison LightGBM / XGBoost / CatBoost (protocole unifié)
- [x] Interprétabilité SHAP (globale + locale)
- [x] Suivi d'expériences MLflow (métriques + graphiques)
- [x] Optimisation des hyperparamètres (GridSearchCV sur les 3 boosters)
- [x] Choix du seuil de décision (F2 / coût métier)
- [x] Runs unifiés `*_final` (mêmes métriques + graphiques pour tous les modèles)
- [x] *Model registry* MLflow — CatBoost enregistré sous `home_credit_default_cat` (alias `champion`)
- [x] API de prédiction FastAPI (score, décision, explication SHAP)
- [x] Dashboard Streamlit (client, comparaison, simulation, monitoring)
- [x] Monitoring : journal des prédictions, latence, dérive du score (PSI)
- [x] Dérive des variables d'entrée (PSI par variable) et alertes Prometheus
- [x] Observabilité OpenTelemetry (Collector → Prometheus) et historique dans le dashboard
- [x] Validation des entrées et des réponses avec Pydantic
- [x] Conteneurisation (Docker, docker compose) et CI/CD (GitHub Actions → GHCR)
- [x] Déploiement cloud (Render) avec échantillon de démonstration embarqué
- [x] Télémétrie en ligne : métriques de l'API dans Grafana Cloud, historique dans le dashboard déployé
- [ ] Alertes de dérive dans Grafana Cloud et notification (e-mail / Slack)
- [ ] Traces (OpenTelemetry → Tempo)

## 👤 Auteur

**Valérian Barreau** — parcours *AI Engineer* / OpenClassrooms.
