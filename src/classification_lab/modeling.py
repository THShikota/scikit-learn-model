"""Fit preprocessing inside each classification pipeline."""

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from regression_lab.modeling import bmi_features

from .schema import BASELINE, LOGISTIC, LOGISTIC_PARAMS, NUMERIC


def with_bmi(frame):
    return frame.assign(imc=bmi_features(frame).ravel())


def build_models() -> dict:
    features = ColumnTransformer(
        [
            ("numeric", StandardScaler(), list(NUMERIC)),
            ("category", OneHotEncoder(drop="first", handle_unknown="error", sparse_output=False), ["genero"]),
        ],
        verbose_feature_names_out=False,
    )
    return {
        BASELINE: DummyClassifier(strategy="prior"),
        LOGISTIC: make_pipeline(FunctionTransformer(with_bmi), features, LogisticRegression(**LOGISTIC_PARAMS)),
    }
