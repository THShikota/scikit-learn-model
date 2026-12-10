import copy
import json
import math
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import pandas as pd
import pytest

from classification_lab.contract import predict, validate_artifact
from classification_lab.export import build_artifact
from classification_lab.schema import FIELDS, LOGISTIC, sigmoid
from regression_lab.serialization import read_json

ARTIFACT = Path("artifacts/classification.json")
FIXTURE = Path("tests/fixtures/classification_contract_vectors.json")
VECTORS = read_json(FIXTURE.read_text(encoding="utf-8"))["vectors"]


@pytest.fixture(scope="module")
def snapshot():
    data = ARTIFACT.read_bytes()
    fixture = read_json(FIXTURE.read_text(encoding="utf-8"))
    assert fixture["artifactSha256"] == sha256(data).hexdigest()
    model = read_json(data.decode("utf-8"))
    assert validate_artifact(model)
    return model


def materialize(value):
    if isinstance(value, dict) and "specialNumber" in value:
        name = value["specialNumber"]
        return 10**400 if name == "integerOverflow" else float(name)
    return value


def mutate(snapshot, name):
    artifact = copy.deepcopy(snapshot)
    models = artifact["scenarios"]["com-sinal"]["models"]
    parameters = models[LOGISTIC]
    if name == "wrongVersion":
        artifact["schemaVersion"] = 2
    elif name == "missingModel":
        del models[LOGISTIC]
    elif name == "wrongOrder":
        parameters["featureOrder"].reverse()
    elif name == "zeroScale":
        parameters["scales"][0] = 0.0
    elif name == "nonFiniteCoefficient":
        parameters["coefficients"][0] = math.inf
    elif name == "overflowPrediction":
        parameters["coefficients"][0] = sys.float_info.max
    else:
        raise AssertionError(name)
    return artifact


@pytest.mark.parametrize("vector", VECTORS, ids=lambda vector: vector["id"])
def test_classification_vectors(snapshot, vector):
    artifact = mutate(snapshot, vector["artifactMutation"]) if "artifactMutation" in vector else snapshot
    inputs = vector["inputs"]
    if isinstance(inputs, dict):
        inputs = {k: materialize(v) for k, v in inputs.items()}
    args = [materialize(vector["threshold"])] if "threshold" in vector else []
    actual = predict(artifact, vector["scenarioId"], vector["modelId"], inputs, *args)
    expected = vector["expected"]
    if expected["ok"]:
        assert actual["probability"] == pytest.approx(expected["probability"], rel=0, abs=1e-12)
        assert {k: value for k, value in actual.items() if k != "probability"} == {
            k: value for k, value in expected.items() if k != "probability"
        }
    else:
        assert actual == expected


def test_pipeline_probability_and_parameter_equivalence(snapshot):
    new, experiments = build_artifact(Path("datasets"))
    for vector in VECTORS:
        if not vector["expected"]["ok"]:
            continue
        scenario, name = vector["scenarioId"], vector["modelId"]
        source = pd.DataFrame([vector["inputs"]], columns=FIELDS)
        reference = experiments[scenario].models[name].predict_proba(source)[0, 1]
        assert reference == pytest.approx(vector["expected"]["probability"], rel=1e-8, abs=1e-8)
    for name in new["scenarios"]:
        for key in ("means", "scales", "coefficients", "intercept"):
            assert new["scenarios"][name]["models"][LOGISTIC][key] == pytest.approx(
                snapshot["scenarios"][name]["models"][LOGISTIC][key], rel=1e-8, abs=1e-8
            )
    assert sigmoid(1000) == 1 and sigmoid(-1000) == 0 and sigmoid(0) == 0.5


def test_class_order_does_not_accept_boolean_aliases(snapshot):
    assert not validate_artifact({**snapshot, "classOrder": [False, True]})


@pytest.mark.parametrize(("raw", "code"), [
    ('{"idade":45,"peso":1e400,"altura":175,"genero":"F"}', "NON_FINITE"),
    ('{"idade":45,"idade":46}', "INVALID_INPUT"),
    ('{"idade":NaN}', "INVALID_INPUT"),
])
def test_classification_cli_json_errors(tmp_path, raw, code):
    path = tmp_path / "input.json"
    path.write_text(raw, encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-m", "classification_lab.cli", "predict", "--scenario", "com-sinal",
         "--model", LOGISTIC, "--inputs", str(path)],
        capture_output=True, text=True, encoding="utf-8", timeout=15,
    )
    assert result.returncode == 1
    assert json.loads(result.stdout)["error"]["code"] == code
