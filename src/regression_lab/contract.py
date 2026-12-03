"""Artifact validation and reference inference using only the standard library."""

import math
import re
from pathlib import Path

from .schema import (
    BASELINE, CATEGORIES, CONTRACT_ID, DATASET_SCHEMA_VERSION, INPUT_FIELDS, REFERENCE_SNAPSHOT,
    SCENARIOS, SCHEMA_VERSION, bmi,
)
from .serialization import read_json

FIELD_SCHEMA = {
    "idade": {"type": "integer", "unit": "anos"},
    "peso": {"type": "number", "unit": "kg"},
    "altura": {"type": "number", "unit": "cm"},
    "genero": {"type": "string"},
}
MODEL_SCHEMA = {
    "linear-multivariada": {
        "inputs": [dict(field=field, **FIELD_SCHEMA[field]) for field in INPUT_FIELDS["linear-multivariada"]],
        "domainKeys": ("idade", "peso", "altura"),
        "order": ["idade", "peso", "altura", "genero_M"],
        "transformation": "one-hot-drop-first-v1",
    },
    "linear-imc": {
        "inputs": [dict(field=field, **FIELD_SCHEMA[field]) for field in INPUT_FIELDS["linear-imc"]],
        "domainKeys": ("peso", "altura", "imc"),
        "order": ["imc"],
        "transformation": "bmi-binary64-v1",
    },
}
_SOURCE_FILES = {
    "__init__.py", "cli.py", "contract.py", "data.py", "export.py", "generation.py",
    "modeling.py", "schema.py", "serialization.py", "training.py",
}


def _number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _binary64(value: int | float) -> float:
    try:
        return float(value)
    except OverflowError:
        return math.inf if value > 0 else -math.inf


def _finite(value: object) -> bool:
    return _number(value) and math.isfinite(_binary64(value))


def _integer(value: object, minimum: int = 0) -> bool:
    return type(value) is int and minimum <= value <= 2**53 - 1


def _keys(value: object, expected) -> bool:
    return isinstance(value, dict) and value.keys() == set(expected)


def _hex(value: object, length: int = 64) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{%s}" % length, value) is not None


def _text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _vector(value: object, length: int) -> bool:
    return isinstance(value, list) and len(value) == length and all(map(_finite, value))


def _score(value: object) -> bool:
    return _keys(value, ("r2", "mae", "rmse")) and all(map(_finite, value.values())) and min(value["mae"], value["rmse"]) >= 0


def _scores(value: object, count: int) -> bool:
    return (
        _keys(value, ("train", "folds", "cvMean", "cvSampleStd", "test"))
        and all(_score(value[key]) for key in ("train", "cvMean", "cvSampleStd", "test"))
        and value["cvSampleStd"]["r2"] >= 0
        and isinstance(value["folds"], list) and len(value["folds"]) == count
        and all(map(_score, value["folds"]))
    )


def _residuals(value: object) -> bool:
    return (
        _keys(value, ("mean", "sampleStd", "quantiles"))
        and _finite(value["mean"]) and _finite(value["sampleStd"]) and value["sampleStd"] >= 0
        and _vector(value["quantiles"], 5) and sorted(value["quantiles"]) == value["quantiles"]
    )


def _model(value: object, model_id: str, folds: int) -> bool:
    expected = MODEL_SCHEMA[model_id]
    fields = {
        "modelId", "inputs", "domains", "transformedFeatures", "transformation", "coefficients",
        "intercept", "rank", "metrics", "testResiduals",
    }
    categorical = model_id == "linear-multivariada"
    if categorical:
        fields.update(("categories", "referenceCategory", "unknownCategory"))
    if not (
        _keys(value, fields) and value["modelId"] == model_id
        and value["inputs"] == expected["inputs"] and value["transformedFeatures"] == expected["order"]
        and value["transformation"] == expected["transformation"]
        and _vector(value["coefficients"], len(expected["order"])) and _finite(value["intercept"])
        and _integer(value["rank"]) and value["rank"] <= len(expected["order"])
        and _scores(value["metrics"], folds) and _residuals(value["testResiduals"])
        and _keys(value["domains"], expected["domainKeys"])
        and all(_vector(domain, 2) and 0 < domain[0] <= domain[1] for domain in value["domains"].values())
    ):
        return False
    if categorical:
        return (
            value["categories"] == list(CATEGORIES) and value["referenceCategory"] == CATEGORIES[0]
            and value["unknownCategory"] == "error"
            and all(_binary64(bound).is_integer() for bound in value["domains"]["idade"])
        )
    return True


def _scenario(value: object, name: str, stream: int, folds: int) -> bool:
    fields = ("scenarioId", "datasetSha256", "generatorStream", "trainSize", "testSize", "foldSizes", "models", "baseline")
    if not (
        _keys(value, fields) and value["scenarioId"] == name and _hex(value["datasetSha256"])
        and _integer(value["generatorStream"]) and value["generatorStream"] == stream
        and _integer(value["trainSize"], 2 * folds) and _integer(value["testSize"], 2)
        and isinstance(value["foldSizes"], list) and len(value["foldSizes"]) == folds
        and _keys(value["models"], MODEL_SCHEMA)
        and all(_model(model, key, folds) for key, model in value["models"].items())
    ):
        return False
    baseline = value["baseline"]
    multi = value["models"]["linear-multivariada"]["domains"]
    simple = value["models"]["linear-imc"]["domains"]
    return (
        all(multi[key] == simple[key] for key in ("peso", "altura"))
        and all(
            _keys(fold, ("train", "validation")) and _integer(fold["train"], 2) and _integer(fold["validation"], 2)
            and fold["train"] + fold["validation"] == value["trainSize"]
            for fold in value["foldSizes"]
        )
        and sum(fold["validation"] for fold in value["foldSizes"]) == value["trainSize"]
        and _keys(baseline, ("modelId", "strategy", "constant", "metrics", "testResiduals"))
        and baseline["modelId"] == BASELINE and baseline["strategy"] == "mean" and _finite(baseline["constant"])
        and _scores(baseline["metrics"], folds) and _residuals(baseline["testResiduals"])
    )


def _protocol(value: object) -> bool:
    if not (
        _keys(value, ("testFraction", "splitSeed", "shuffle", "crossValidation"))
        and _finite(value["testFraction"]) and 0 < value["testFraction"] < 1
        and _integer(value["splitSeed"]) and value["shuffle"] is True
    ):
        return False
    cv = value["crossValidation"]
    return (
        _keys(cv, ("method", "seed", "folds", "shuffle")) and cv["method"] == "KFold"
        and _integer(cv["seed"]) and _integer(cv["folds"], 2) and cv["shuffle"] is True
    )


def validate_artifact(value: object) -> bool:
    fields = ("schemaVersion", "contractId", "datasetSchemaVersion", "generator", "code", "libraries", "protocol", "limitations", "scenarios")
    if not (
        _keys(value, fields)
        and _integer(value["schemaVersion"]) and value["schemaVersion"] == SCHEMA_VERSION
        and value["contractId"] == CONTRACT_ID
        and _integer(value["datasetSchemaVersion"]) and value["datasetSchemaVersion"] == DATASET_SCHEMA_VERSION
        and _text(value["limitations"]) and _protocol(value["protocol"])
        and _keys(value["scenarios"], SCENARIOS)
        and _keys(value["libraries"], ("python", "numpy", "pandas", "scikit-learn", "scipy"))
        and all(map(_text, value["libraries"].values()))
    ):
        return False
    generator, code = value["generator"], value["code"]
    folds = value["protocol"]["crossValidation"]["folds"]
    return (
        _keys(generator, ("version", "algorithm", "seed")) and generator["version"] == "1.0.0"
        and generator["algorithm"] == "PCG64" and _integer(generator["seed"])
        and _keys(code, ("baseRevision", "state", "hashFormat", "sourceFiles"))
        and _hex(code["baseRevision"], 40) and code["state"] == REFERENCE_SNAPSHOT
        and code["hashFormat"] == "sha256-utf8-lf" and _keys(code["sourceFiles"], _SOURCE_FILES)
        and all(map(_hex, code["sourceFiles"].values()))
        and all(_scenario(value["scenarios"][name], name, stream, folds) for stream, name in enumerate(SCENARIOS))
        and all(
            scenario["testSize"] == math.ceil((scenario["trainSize"] + scenario["testSize"]) * value["protocol"]["testFraction"])
            for scenario in value["scenarios"].values()
        )
    )


def load_artifact(path: Path) -> object:
    try:
        return read_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return None


def _failure(code: str, field: str | None = None) -> dict:
    return {"ok": False, "error": {"code": code, "field": field}}


def predict(artifact: object, scenario: object, model: object, inputs: object) -> dict:
    if not validate_artifact(artifact):
        return _failure("INVALID_ARTIFACT")
    if not isinstance(scenario, str) or scenario not in SCENARIOS:
        return _failure("UNKNOWN_SCENARIO")
    if not isinstance(model, str) or model not in INPUT_FIELDS:
        return _failure("UNKNOWN_MODEL")
    if not isinstance(inputs, dict) or not all(isinstance(key, str) for key in inputs):
        return _failure("INVALID_INPUT")
    expected = INPUT_FIELDS[model]
    for field in expected:
        if field not in inputs:
            return _failure("MISSING_FIELD", field)
    extras = inputs.keys() - set(expected)
    if extras:
        return _failure("UNEXPECTED_FIELD", min(extras))

    numbers = {}
    for field in expected:
        raw = inputs[field]
        if field == "genero":
            if not isinstance(raw, str):
                return _failure("INVALID_TYPE", field)
        elif not _number(raw):
            return _failure("INVALID_TYPE", field)
        else:
            value = _binary64(raw)
            if field == "idade" and math.isfinite(value) and not value.is_integer():
                return _failure("INVALID_TYPE", field)
            numbers[field] = value
    for field, value in numbers.items():
        if not math.isfinite(value):
            return _failure("NON_FINITE", field)

    parameters = artifact["scenarios"][scenario]["models"][model]
    if "genero" in expected and inputs["genero"] not in parameters["categories"]:
        return _failure("UNKNOWN_CATEGORY", "genero")
    domains = parameters["domains"]
    for field, value in numbers.items():
        if not domains[field][0] <= value <= domains[field][1]:
            return _failure("OUT_OF_DOMAIN", field)

    if model == "linear-imc":
        try:
            derived = bmi(numbers["peso"], numbers["altura"])
        except ValueError:
            return _failure("NON_FINITE", "imc")
        if not domains["imc"][0] <= derived <= domains["imc"][1]:
            return _failure("OUT_OF_DOMAIN", "imc")
        numbers["imc"] = derived
    else:
        numbers["genero_M"] = float(inputs["genero"] != parameters["referenceCategory"])

    prediction = _binary64(parameters["intercept"])
    for field, coefficient in zip(parameters["transformedFeatures"], parameters["coefficients"], strict=True):
        prediction += _binary64(coefficient) * numbers[field]
    if not math.isfinite(prediction):
        return _failure("NON_FINITE", "prediction")
    return {"ok": True, "scenarioId": scenario, "modelId": model, "prediction": prediction}
