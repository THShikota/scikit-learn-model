import copy
import hashlib
import json
import math
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from regression_lab import serialization
from regression_lab.contract import load_artifact, predict, validate_artifact
from regression_lab.schema import CONTRACT_ID, REFERENCE_SNAPSHOT, bmi
from regression_lab.serialization import write_json

FIXTURE = Path("tests/fixtures/ml_contract_vectors.json")
VECTORS = json.loads(FIXTURE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def artifact():
    identity = VECTORS["artifact"]
    path = Path(identity["path"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == identity["sha256"]
    result = load_artifact(path)
    assert validate_artifact(result)
    assert result["contractId"] == VECTORS["contractId"] == CONTRACT_ID
    assert result["schemaVersion"] == VECTORS["schemaVersion"] == 1
    assert result["code"]["state"] == REFERENCE_SNAPSHOT
    return result


def close_to_reference(value, expected):
    return abs(value - expected) <= max(1e-10, 1e-12 * abs(expected))


def apply_mutation(artifact, mutation):
    changed = copy.deepcopy(artifact)
    model = changed["scenarios"]["com-sinal"]["models"]["linear-multivariada"]
    if mutation == "wrongVersion":
        changed["schemaVersion"] = 2
    elif mutation == "wrongDimensions":
        model["coefficients"].pop()
    elif mutation == "wrongOrder":
        model["transformedFeatures"].reverse()
    elif mutation == "missingMetadata":
        del changed["code"]
    elif mutation == "nonFiniteCoefficient":
        model["coefficients"][0] = math.inf
    elif mutation == "overflowPrediction":
        model["coefficients"][0] = 1e308
    else:
        raise AssertionError(mutation)
    return changed


def materialize(value):
    if isinstance(value, dict) and "specialNumber" in value:
        label = value["specialNumber"]
        return 10**400 if label == "integerOverflow" else float(label)
    return value


@pytest.mark.parametrize("vector", VECTORS["vectors"], ids=lambda vector: vector["id"])
def test_contract_shared_vectors(artifact, vector):
    candidate = apply_mutation(artifact, vector["artifactMutation"]) if "artifactMutation" in vector else artifact
    raw = vector["inputs"]
    inputs = {key: materialize(raw[key]) for key in vector.get("inputKeyOrder", raw)} if isinstance(raw, dict) else raw
    assert "expectedImc" not in vector or bmi(inputs["peso"], inputs["altura"]) == vector["expectedImc"]
    expected = vector["expected"]
    observed = predict(candidate, vector["scenarioId"], vector["modelId"], inputs)
    if expected["ok"]:
        assert observed.keys() == expected.keys()
        assert observed["ok"] is True
        assert observed["scenarioId"] == expected["scenarioId"]
        assert observed["modelId"] == expected["modelId"]
        assert close_to_reference(observed["prediction"], expected["prediction"])
    else:
        assert observed == expected


def test_strict_json_loading_and_atomic_write(artifact, tmp_path):
    destination = tmp_path / "artifact.json"
    write_json(destination, artifact)
    original = destination.read_bytes()
    write_json(destination, artifact)
    assert original == destination.read_bytes()
    with pytest.raises(ValueError):
        write_json(destination, {"invalid": math.nan})
    assert original == destination.read_bytes()
    for content in ('{"x":1,"x":2}', '{"x":Infinity}', '{"x":NaN}', '{"missing":'):
        destination.write_text(content, encoding="utf-8")
        assert predict(load_artifact(destination), "com-sinal", "linear-imc", {})["error"]["code"] == "INVALID_ARTIFACT"


@pytest.mark.parametrize("stage", ["write", "replace"])
def test_atomic_output_discards_temporary_file_after_failure(tmp_path, monkeypatch, stage):
    path = tmp_path / "artifact.json"
    path.write_bytes(b"original")
    temporary_file = serialization.NamedTemporaryFile

    def fail(*args):
        raise OSError("injected failure")

    @contextmanager
    def fail_during_write(**kwargs):
        with temporary_file(**kwargs) as stream:
            stream.write(b"partial")
            yield SimpleNamespace(name=stream.name, write=fail)

    if stage == "write":
        monkeypatch.setattr(serialization, "NamedTemporaryFile", fail_during_write)
    else:
        monkeypatch.setattr(serialization.os, "replace", fail)
    with pytest.raises(OSError, match="injected failure"):
        serialization.write_bytes(path, b"replacement")
    assert path.read_bytes() == b"original"
    assert list(tmp_path.iterdir()) == [path]


def test_artifact_checks_nested_metadata_and_types(artifact):
    paths = [
        ("generator", "version"), ("protocol", "crossValidation", "folds"),
        ("scenarios", "sem-sinal", "baseline", "constant"),
        ("scenarios", "com-sinal", "models", "linear-imc", "domains"),
        ("scenarios", "com-sinal", "models", "linear-multivariada", "referenceCategory"),
    ]
    for path in paths:
        candidate = copy.deepcopy(artifact)
        target = candidate
        for part in path[:-1]:
            target = target[part]
        target[path[-1]] = False
        assert not validate_artifact(candidate)
