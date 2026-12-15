"""Linear models of oil and non-associated gas production.

Production spans eight orders of magnitude, so both models work on a log
scale: log1p of the target and log1p of the count-like inputs. With raw
counts as inputs, a few large rows push the log prediction far past any
real value, and turning it back into barrels or MCF overflows the error.
rate is never an input, because it is worked out from production.
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

OIL_COUNTS = [
    "oil_wells_count",
    "NAgas_production",
    "oil_wells_dayson",
    "gas_wells_count",
    "gas_wells_dayson",
]
GAS_COUNTS = [
    "oil_wells_count",
    "oil_production",
    "oil_wells_dayson",
    "gas_wells_count",
    "gas_wells_dayson",
]
OIL_FEATURES = ["year", *OIL_COUNTS]
GAS_FEATURES = ["year", *GAS_COUNTS]


def log_linear(counts: list[str]) -> Pipeline:
    """Pipeline that predicts a log1p target from year and log1p(counts)."""
    scale = ColumnTransformer(
        [
            ("counts", FunctionTransformer(np.log1p), counts),
            ("year", "passthrough", ["year"]),
        ]
    )
    return Pipeline(
        [("log", scale), ("scaler", StandardScaler()), ("model", LinearRegression())]
    )


def oil_model() -> Pipeline:
    return log_linear(OIL_COUNTS)


def gas_model() -> Pipeline:
    return log_linear(GAS_COUNTS)


def predict_volume(fitted: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """Predicted production in the target's own units (barrels or MCF)."""
    return np.expm1(fitted.predict(X))
