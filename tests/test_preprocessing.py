import json
from pathlib import Path

import numpy as np
import pandas as pd

from api.preprocessing import ANOM_FLAG_COL, build_dummy_columns, preprocess

FIXTURES = Path(__file__).parent / "fixtures"


def test_features_identiques_au_notebook(model):
    """Les 3 premières lignes de application_train donnent exactement l'exemple
    d'entrée enregistré dans MLflow avec le modèle (X_df.head(3) du notebook)."""
    raw = pd.read_csv(FIXTURES / "train_sample.csv")
    example = json.loads((FIXTURES / "expected_features.json").read_text())
    expected = pd.DataFrame(example["data"], columns=example["columns"]).astype(float)

    features = preprocess(raw, model.schema)

    assert list(features.columns) == model.schema.feature_columns
    pd.testing.assert_frame_equal(features.reset_index(drop=True), expected)


def test_predictions_identiques_au_registry(model):
    """Probabilités du modèle champion (MLflow) sur ces 3 clients : non-régression."""
    raw = pd.read_csv(FIXTURES / "train_sample.csv")
    np.testing.assert_allclose(model.predict_proba(raw), [0.906465, 0.325820, 0.321568], atol=1e-6)


def test_anomalie_days_employed_et_age(model):
    raw = pd.DataFrame([{"DAYS_EMPLOYED": 365243, "DAYS_BIRTH": -12000}, {"DAYS_EMPLOYED": -500, "DAYS_BIRTH": -9000}])
    features = preprocess(raw, model.schema)
    assert np.isnan(features.loc[0, "DAYS_EMPLOYED"])
    assert features.loc[0, ANOM_FLAG_COL] == 1.0
    assert features.loc[1, "DAYS_EMPLOYED"] == -500
    assert features.loc[1, ANOM_FLAG_COL] == 0.0
    assert features["DAYS_BIRTH"].tolist() == [12000, 9000]


def test_variables_absentes_traitees_comme_manquantes(model):
    features = preprocess(pd.DataFrame([{}]), model.schema)
    dummies = list(model.schema.dummy_columns)
    assert features.shape == (1, len(model.schema.feature_columns))
    assert features[model.schema.numeric_columns].isna().all(axis=None)
    assert (features[dummies] == 0).all(axis=None)


def test_one_hot_et_modalite_inconnue(model):
    known = preprocess(pd.DataFrame([{"CODE_GENDER": "F"}]), model.schema)
    unknown = preprocess(pd.DataFrame([{"CODE_GENDER": "Z"}]), model.schema)
    assert known.loc[0, "CODE_GENDER_F"] == 1.0 and known.loc[0, "CODE_GENDER_M"] == 0.0
    assert unknown.filter(like="CODE_GENDER_").sum(axis=1).iloc[0] == 0.0


def test_build_dummy_columns_prefixe_le_plus_long():
    dummies = build_dummy_columns(
        ["AGE", "TYPE_A", "TYPE_SUITE_B"], numeric_columns=["AGE"], categorical_columns=["TYPE", "TYPE_SUITE"]
    )
    assert dummies == {"TYPE_A": ("TYPE", "A"), "TYPE_SUITE_B": ("TYPE_SUITE", "B")}
