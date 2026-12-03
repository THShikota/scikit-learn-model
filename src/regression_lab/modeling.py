"""Feature engineering and model definitions."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

from .schema import BASELINE, bmi


def bmi_features(frame: pd.DataFrame) -> np.ndarray:
    values = [bmi(float(weight), float(height)) for weight, height in frame[["peso", "altura"]].itertuples(index=False)]
    return np.asarray(values, dtype=np.float64).reshape(-1, 1)


def _bmi_names(transformer, input_features) -> list[str]:
    return ["imc"]


def build_models() -> dict:
    preprocess = ColumnTransformer(
        [
            ("numericos", "passthrough", ["idade", "peso", "altura"]),
            ("categoria", OneHotEncoder(drop="first", handle_unknown="error", sparse_output=False), ["genero"]),
        ],
        verbose_feature_names_out=False,
    )
    return {
        BASELINE: DummyRegressor(strategy="mean"),
        "linear-multivariada": Pipeline([("features", preprocess), ("regressor", LinearRegression())]),
        "linear-imc": Pipeline([
            ("features", FunctionTransformer(bmi_features, feature_names_out=_bmi_names)),
            ("regressor", LinearRegression()),
        ]),
    }
