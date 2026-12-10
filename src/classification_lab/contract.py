"""Versioned classification contract with standard-library inference."""

import math
import re

from .schema import (
    BASELINE, CATEGORIES, CLASSES, CONTRACT_ID, DEFAULT_THRESHOLD, DOMAINS, FIELDS, INPUTS,
    LABELS, LOGISTIC, MODELS, NOTICE, NUMERIC, ORDER, SCENARIOS, SCHEMA_VERSION, bmi, sigmoid,
)


def _as_float(value):
    try:
        return float(value)
    except OverflowError:
        return math.inf if value > 0 else -math.inf


def _numeric(value):
    return type(value) in (float, int)


def _finite(value):
    return _numeric(value) and math.isfinite(_as_float(value))


def _vector(value, length):
    return isinstance(value, list) and len(value) == length and all(map(_finite, value))


def _probability(value):
    return _finite(value) and 0 <= value <= 1


def _digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def validate_artifact(artifact) -> bool:
    if not isinstance(artifact, dict):
        return False
    scenarios = artifact.get("scenarios")
    classes = artifact.get("classOrder")
    if not (
        type(artifact.get("schemaVersion")) is int and artifact["schemaVersion"] == SCHEMA_VERSION
        and artifact.get("contractId") == CONTRACT_ID and artifact.get("inputs") == INPUTS
        and classes == CLASSES and all(type(value) is int for value in classes)
        and artifact.get("classLabels") == LABELS
        and artifact.get("notice") == NOTICE and artifact.get("defaultThreshold") == DEFAULT_THRESHOLD
        and artifact.get("thresholdRule") == "probability >= threshold"
        and isinstance(scenarios, dict) and scenarios.keys() == SCENARIOS.keys()
        and isinstance(artifact.get("provenance"), dict)
    ):
        return False
    for scenario, values in scenarios.items():
        if not isinstance(values, dict) or values.get("scenarioId") != scenario or not _digest(values.get("datasetSha256")):
            return False
        models = values.get("models")
        if not isinstance(models, dict) or set(models) != set(MODELS):
            return False
        baseline, logistic = models[BASELINE], models[LOGISTIC]
        if not isinstance(baseline, dict) or not _probability(baseline.get("probability")) or not isinstance(logistic, dict):
            return False
        size = len(NUMERIC)
        if not (
            logistic.get("featureOrder") == list(ORDER)
            and logistic.get("referenceCategory") == CATEGORIES[0]
            and logistic.get("transform") == "bmi-binary64-standard-scaler-drop-first-v1"
            and _vector(logistic.get("means"), size) and _vector(logistic.get("scales"), size)
            and all(scale > 0 for scale in logistic["scales"])
            and _vector(logistic.get("coefficients"), len(ORDER)) and _finite(logistic.get("intercept"))
        ):
            return False
    return True


def _error(code, field=None):
    return {"ok": False, "error": {"code": code, "field": field}}


def predict(artifact, scenario, model, inputs, threshold=DEFAULT_THRESHOLD):
    if not validate_artifact(artifact):
        return _error("INVALID_ARTIFACT")
    if not isinstance(scenario, str) or scenario not in SCENARIOS:
        return _error("UNKNOWN_SCENARIO")
    if not isinstance(model, str) or model not in MODELS:
        return _error("UNKNOWN_MODEL")
    if not isinstance(inputs, dict) or any(not isinstance(key, str) for key in inputs):
        return _error("INVALID_INPUT")
    for field in FIELDS:
        if field not in inputs:
            return _error("MISSING_FIELD", field)
    extra = set(inputs) - set(FIELDS)
    if extra:
        return _error("UNEXPECTED_FIELD", min(extra))
    numbers = {}
    for name in DOMAINS:
        value = inputs[name]
        if not _numeric(value):
            return _error("INVALID_TYPE", name)
        numbers[name] = _as_float(value)
    if not isinstance(inputs["genero"], str):
        return _error("INVALID_TYPE", "genero")
    if not _numeric(threshold):
        return _error("INVALID_TYPE", "threshold")
    for name, number in {**numbers, "threshold": _as_float(threshold)}.items():
        if not math.isfinite(number):
            return _error("NON_FINITE", name)
    if not numbers["idade"].is_integer():
        return _error("INVALID_TYPE", "idade")
    if inputs["genero"] not in CATEGORIES:
        return _error("UNKNOWN_CATEGORY", "genero")
    for name, (lower, upper) in DOMAINS.items():
        if not lower <= numbers[name] <= upper:
            return _error("OUT_OF_DOMAIN", name)
    if not 0 <= threshold <= 1:
        return _error("OUT_OF_DOMAIN", "threshold")
    params = artifact["scenarios"][scenario]["models"][model]
    if model == BASELINE:
        probability = params["probability"]
    else:
        numbers["imc"] = bmi(numbers["peso"], numbers["altura"])
        scaled = [(numbers[name] - avg) / scale for name, avg, scale in
                  zip(NUMERIC, params["means"], params["scales"], strict=True)]
        features = [*scaled, float(inputs["genero"] == "M")]
        linear = 0.0
        for coefficient, feature in zip(params["coefficients"], features, strict=True):
            linear += coefficient * feature
        linear += params["intercept"]
        if not math.isfinite(linear):
            return _error("NON_FINITE", "prediction")
        probability = sigmoid(linear)
    classification = int(probability >= threshold)
    return {"ok": True, "scenarioId": scenario, "modelId": model, "probability": probability,
            "threshold": threshold, "classId": classification, "label": LABELS[classification]}
