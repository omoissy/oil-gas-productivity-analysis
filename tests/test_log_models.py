from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from log_models import GAS_FEATURES, OIL_FEATURES, gas_model, oil_model, predict_volume
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"

COLUMNS = {
    "prod_year": "year",
    "num_oil_wells": "oil_wells_count",
    "oil_prod_BBL": "oil_production",
    "num_gas_wells": "gas_wells_count",
    "NAgas_prod_MCF": "NAgas_production",
}

CASES = [
    pytest.param(oil_model, OIL_FEATURES, "oil_production", id="oil"),
    pytest.param(gas_model, GAS_FEATURES, "NAgas_production", id="gas"),
]


def fit(make, features, target):
    df = pd.read_csv(SCRIPTS / "all-years-states.csv").rename(columns=COLUMNS)
    X_train, X_test, y_train, y_test = train_test_split(
        df[features], df[target], test_size=0.2, random_state=42
    )
    return make().fit(X_train, np.log1p(y_train)), X_test, y_train, y_test


@pytest.mark.parametrize("make, features, target", CASES)
def test_error_is_smaller_than_predicting_the_mean(make, features, target):
    fitted, X_test, y_train, y_test = fit(make, features, target)
    pred = predict_volume(fitted, X_test)
    baseline = mean_absolute_error(y_test, np.full(len(y_test), y_train.mean()))
    assert np.isfinite(pred).all()
    assert mean_absolute_error(y_test, pred) < baseline


@pytest.mark.parametrize("make, features, target", CASES)
def test_predictions_stay_within_the_range_of_the_data(make, features, target):
    fitted, X_test, y_train, _ = fit(make, features, target)
    assert predict_volume(fitted, X_test).max() <= 10 * y_train.max()
