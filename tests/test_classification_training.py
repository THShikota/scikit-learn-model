from pathlib import Path

import numpy as np
import pytest
from sklearn.base import clone

from classification_lab.data import generate_csv, parse_dataset
from classification_lab.modeling import with_bmi
from classification_lab.schema import BASELINE, FIELDS, LOGISTIC, NUMERIC, ORDER, SCENARIOS
from classification_lab.training import evaluate, partitions, run_experiment


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_classification_dataset_and_stratified_partitions(scenario):
    data = Path("datasets", SCENARIOS[scenario]).read_bytes()
    assert data == generate_csv(scenario) == generate_csv(scenario)
    frame = parse_dataset(data)
    y = frame.alvo_sintetico
    train, test, folds = partitions(y)
    assert len(frame) == 2000
    assert len(train) == 1500 and len(test) == 500
    assert not set(train) & set(test)
    assert abs(y.iloc[train].mean() - y.mean()) <= 1 / len(train)
    assert abs(y.iloc[test].mean() - y.mean()) <= 1 / len(test)
    assert len(folds) == 5
    assert sorted(np.concatenate([check for _, check in folds]).tolist()) == list(range(len(train)))
    for fit, check in folds:
        assert len(fit) == 1200 and len(check) == 300 and not set(fit) & set(check)
        assert abs(y.iloc[train[check]].mean() - y.iloc[train].mean()) <= 1 / len(check)


def test_binary_schema_rejects_nonbinary_target():
    with pytest.raises(ValueError, match="binárias"):
        parse_dataset(b"id_registro,genero,idade,peso,altura,alvo_sintetico\n1,M,23,70,172,2\n")


def test_metrics_counts_and_zero_divisions():
    scores = evaluate([0, 1, 1, 0], [0.1, 0.3, 0.4, 0.2])
    assert scores["confusionMatrix"] == [[2, 0], [2, 0]]
    assert scores["precision"] == scores["recall"] == scores["f1"] == 0
    assert scores["specificity"] == scores["rocAuc"] == 1
    assert scores["averagePrecision"] == 1
    assert evaluate([0, 1], [0.5, 0.5])["confusionMatrix"] == [[0, 1], [0, 1]]


def test_fold_preprocessing_and_baseline():
    result = run_experiment(Path("datasets", SCENARIOS["com-sinal"]))
    x = result.frame.loc[:, list(FIELDS)]
    y = result.frame.alvo_sintetico
    train, test, folds = partitions(y)
    fit, validate = folds[0]
    pipe = clone(result.models[LOGISTIC]).fit(x.iloc[train[fit]], y.iloc[train[fit]])
    transformer = pipe.named_steps["columntransformer"]
    assert list(transformer.get_feature_names_out()) == list(ORDER)
    assert transformer.named_transformers_["numeric"].mean_ == pytest.approx(
        with_bmi(x.iloc[train[fit]])[list(NUMERIC)].mean().to_numpy()
    )
    probability = pipe.predict_proba(x.iloc[train[validate]])[:, 1]
    assert result.scores[LOGISTIC]["folds"][0] == evaluate(y.iloc[train[validate]], probability)
    assert result.test_probabilities[BASELINE] == pytest.approx(np.full(len(test), y.iloc[train].mean()))
    for name, probability in result.test_probabilities.items():
        assert result.scores[name]["test"] == evaluate(y.iloc[test], probability)
