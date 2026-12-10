"""Stratified experiment and metrics on out-of-sample probabilities."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score, brier_score_loss,
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split

from .data import parse_dataset
from .modeling import build_models
from .schema import CLASSES, DEFAULT_THRESHOLD, FIELDS, PROTOCOL


@dataclass
class Experiment:
    dataset_hash: str
    frame: object
    train: np.ndarray
    test: np.ndarray
    models: dict
    scores: dict
    test_probabilities: dict


def partitions(target):
    train, test = train_test_split(
        np.arange(len(target)), test_size=PROTOCOL["testFraction"], random_state=PROTOCOL["splitSeed"],
        stratify=target,
    )
    if min(np.bincount(target.iloc[train], minlength=2)) < PROTOCOL["folds"] or len(set(target.iloc[test])) != 2:
        raise ValueError("Representação de classes insuficiente para divisão estratificada")
    cv = StratifiedKFold(n_splits=PROTOCOL["folds"], shuffle=True, random_state=PROTOCOL["cvSeed"])
    return train, test, list(cv.split(train, target.iloc[train]))


def evaluate(y, probability, threshold=DEFAULT_THRESHOLD) -> dict:
    chosen = np.asarray(probability) >= threshold
    matrix = confusion_matrix(y, chosen, labels=CLASSES)
    tn, fp, _, _ = matrix.ravel()
    return {
        "accuracy": float(accuracy_score(y, chosen)),
        "balancedAccuracy": float(balanced_accuracy_score(y, chosen)),
        "precision": float(precision_score(y, chosen, zero_division=0)),
        "recall": float(recall_score(y, chosen, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "f1": float(f1_score(y, chosen, zero_division=0)),
        "rocAuc": float(roc_auc_score(y, probability)),
        "averagePrecision": float(average_precision_score(y, probability)),
        "brier": float(brier_score_loss(y, probability, pos_label=1)),
        "confusionMatrix": matrix.tolist(),
    }


def run_experiment(path: Path) -> Experiment:
    content = path.read_bytes()
    frame = parse_dataset(content)
    x = frame.loc[:, list(FIELDS)]
    y = frame["alvo_sintetico"]
    train, test, folds = partitions(y)
    x_train, y_train = x.iloc[train], y.iloc[train]
    models = build_models()
    scores, probabilities = {}, {}
    for name, model in models.items():
        fold_scores = []
        for fit, validate in folds:
            fitted = clone(model).fit(x_train.iloc[fit], y_train.iloc[fit])
            fold_scores.append(evaluate(y_train.iloc[validate], fitted.predict_proba(x_train.iloc[validate])[:, 1]))
        model.fit(x_train, y_train)
        probabilities[name] = model.predict_proba(x.iloc[test])[:, 1]
        scores[name] = {
            "test": evaluate(y.iloc[test], probabilities[name]),
            "folds": fold_scores,
            "cvMean": {key: mean(fold[key] for fold in fold_scores) for key in fold_scores[0] if key != "confusionMatrix"},
            "cvSampleStd": {key: stdev(fold[key] for fold in fold_scores) for key in fold_scores[0] if key != "confusionMatrix"},
        }
    return Experiment(sha256(content).hexdigest(), frame, train, test, models, scores, probabilities)
