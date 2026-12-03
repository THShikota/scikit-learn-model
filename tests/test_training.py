from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from regression_lab.data import features_and_target, load_dataset
from regression_lab.modeling import bmi_features, build_models
from regression_lab.schema import BASELINE, SCENARIOS, bmi
from regression_lab.training import make_partitions, metrics, run_experiment


def test_bmi_uses_binary64_and_validates_denominator():
    assert bmi(80.25, 172.5) == pytest.approx(80.25 / 1.725**2)
    for height in (0.0, -1.0, 1e-300, 1e300, float("inf")):
        with pytest.raises(ValueError):
            bmi(80.0, height)
    np.testing.assert_allclose(bmi_features(pd.DataFrame({"peso": [80.25], "altura": [172.5]})), [[bmi(80.25, 172.5)]])


def test_disjoint_reproducible_partitions_and_shared_folds():
    train, test, folds = make_partitions(1000)
    assert len(train) == 750 and len(test) == 250
    assert set(train).isdisjoint(test)
    assert set(train) | set(test) == set(range(1000))
    next_train, next_test, next_folds = make_partitions(1000)
    np.testing.assert_array_equal(train, next_train)
    np.testing.assert_array_equal(test, next_test)
    validation = []
    for (fit, assess), (new_fit, new_assess) in zip(folds, next_folds, strict=True):
        assert len(fit) == 600 and len(assess) == 150
        assert set(fit).isdisjoint(assess)
        assert set(train[assess]).isdisjoint(test)
        np.testing.assert_array_equal(fit, new_fit)
        np.testing.assert_array_equal(assess, new_assess)
        validation.extend(assess)
    assert sorted(validation) == list(range(750))


def test_unseen_category_is_not_discovered_on_evaluation():
    data = pd.DataFrame({"idade": [20, 30, 45], "peso": [80, 90, 95], "altura": [160, 170, 180], "genero": ["F", "F", "M"]})
    categories = build_models()["linear-multivariada"].fit(data.iloc[:2], [2, 3])
    preprocessor = categories.named_steps["features"]
    assert preprocessor.named_transformers_["categoria"].categories_[0].tolist() == ["F"]
    with pytest.raises(ValueError, match="unknown categories"):
        categories.predict(data.iloc[2:])


def test_holdout_targets_cannot_affect_fitted_models(tmp_path):
    path = Path("datasets") / SCENARIOS["com-sinal"]
    initial = run_experiment("com-sinal", path)
    data = load_dataset(path)
    train, test, folds = make_partitions(len(data))
    x, y = features_and_target(data)
    assert initial.models[BASELINE].constant_.item() == pytest.approx(y.iloc[train].mean())
    for fold, (fit, assess) in enumerate(folds):
        for name, estimator in build_models().items():
            estimator.fit(x.iloc[train[fit]], y.iloc[train[fit]])
            expected = metrics(y.iloc[train[assess]], estimator.predict(x.iloc[train[assess]]))
            assert initial.metrics[name]["folds"][fold] == expected
    data.loc[test, "alvo_sintetico"] += 1000
    altered = tmp_path / "different-holdout.csv"
    data.to_csv(altered, index=False)
    final = run_experiment("com-sinal", altered)
    for name, model in initial.models.items():
        retrained = final.models[name]
        np.testing.assert_allclose(model.predict(x), retrained.predict(x), atol=1e-12, rtol=1e-12)
        if name != BASELINE:
            before, after = model.named_steps["regressor"], retrained.named_steps["regressor"]
            np.testing.assert_allclose(before.coef_, after.coef_, atol=1e-12, rtol=1e-12)
            assert before.intercept_ == pytest.approx(after.intercept_, abs=1e-12)
        for key in ("train", "cvMean", "cvSampleStd"):
            assert initial.metrics[name][key] == pytest.approx(final.metrics[name][key], abs=1e-12)
        assert initial.metrics[name]["test"] != final.metrics[name]["test"]


def test_preprocessing_order_rank_and_finite_predictions():
    result = run_experiment("com-sinal", Path("datasets/com_sinal.csv"))
    multiple = result.models["linear-multivariada"]
    encoder = multiple.named_steps["features"].named_transformers_["categoria"]
    assert encoder.categories_[0][encoder.drop_idx_[0]] == "F"
    for name, order in (("linear-multivariada", ["idade", "peso", "altura", "genero_M"]), ("linear-imc", ["imc"])):
        fitted = result.models[name]
        assert fitted.named_steps["features"].get_feature_names_out().tolist() == order
        assert fitted.named_steps["regressor"].coef_.shape == (len(order),)
        assert fitted.named_steps["regressor"].rank_ == len(order)
        assert np.isfinite(fitted.predict(result.train_features)).all()


def test_metrics_have_known_scale_and_preserve_negative_r2():
    assert metrics([0, 2], [2, 0]) == {"r2": -3.0, "mae": 2.0, "rmse": 2.0}
