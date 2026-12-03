"""Fixed train/test protocol and comparison on shared cross-validation folds."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, train_test_split

from .data import features_and_target, parse_dataset
from .modeling import bmi_features, build_models
from .schema import SCENARIOS

SPLIT_SEED = 51
CV_SEED = 51
TEST_SIZE = 0.25
N_FOLDS = 5
METRIC_NAMES = ("r2", "mae", "rmse")


@dataclass
class Experiment:
    scenario: str
    dataset_hash: str
    train_features: pd.DataFrame
    train_size: int
    test_size: int
    fold_sizes: list[dict[str, int]]
    models: dict
    metrics: dict
    test_residuals: dict


def make_partitions(size: int) -> tuple:
    train, test = train_test_split(np.arange(size), test_size=TEST_SIZE, random_state=SPLIT_SEED)
    if len(train) < 2 * N_FOLDS or len(test) < 2:
        raise ValueError("Cada fold de validação e o teste exigem pelo menos dois registros")
    folds = list(KFold(N_FOLDS, shuffle=True, random_state=CV_SEED).split(train))
    return train, test, folds


def metrics(observed, predicted) -> dict[str, float]:
    return {
        "r2": float(r2_score(observed, predicted)),
        "mae": float(mean_absolute_error(observed, predicted)),
        "rmse": float(root_mean_squared_error(observed, predicted)),
    }


def _residual_summary(observed, predicted) -> dict:
    residual = np.asarray(observed) - predicted
    return {
        "mean": float(np.mean(residual)),
        "sampleStd": float(np.std(residual, ddof=1)),
        "quantiles": np.quantile(residual, [0, 0.25, 0.5, 0.75, 1]).tolist(),
    }


def run_experiment(scenario: str, path: Path) -> Experiment:
    if scenario not in SCENARIOS:
        raise ValueError("Cenário desconhecido")
    content = path.read_bytes()
    frame = parse_dataset(content)
    x, y = features_and_target(frame)
    train, test, folds = make_partitions(len(frame))
    x_train, y_train = x.iloc[train], y.iloc[train]
    x_test, y_test = x.iloc[test], y.iloc[test]
    models = build_models()
    results = {}
    test_residuals = {}
    for name, model in models.items():
        validation = []
        for fit, assess in folds:
            fitted = clone(model).fit(x_train.iloc[fit], y_train.iloc[fit])
            validation.append(metrics(y_train.iloc[assess], fitted.predict(x_train.iloc[assess])))
        model.fit(x_train, y_train)
        predicted = model.predict(x_test)
        results[name] = {
            "train": metrics(y_train, model.predict(x_train)),
            "folds": validation,
            "cvMean": {k: mean(fold[k] for fold in validation) for k in METRIC_NAMES},
            "cvSampleStd": {k: stdev(fold[k] for fold in validation) for k in METRIC_NAMES},
            "test": metrics(y_test, predicted),
        }
        test_residuals[name] = _residual_summary(y_test, predicted)
    return Experiment(
        scenario, sha256(content).hexdigest(), x_train, len(train), len(test),
        [{"train": len(fit), "validation": len(assess)} for fit, assess in folds],
        models, results, test_residuals,
    )


def train_domains(experiment: Experiment) -> dict:
    train = experiment.train_features
    domains = {name: [float(train[name].min()), float(train[name].max())] for name in ("idade", "peso", "altura")}
    derived = bmi_features(train)
    return {**domains, "imc": [float(derived.min()), float(derived.max())]}
