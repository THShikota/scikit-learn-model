"""Regenerate shared contract vectors from fitted pipelines, never from predict()."""

import hashlib
import math
from pathlib import Path

import pandas as pd

from regression_lab.contract import load_artifact, validate_artifact
from regression_lab.schema import CONTRACT_ID, INPUT_FIELDS, SCENARIOS, SCHEMA_VERSION
from regression_lab.serialization import write_json
from regression_lab.training import run_experiment

ARTIFACT = Path("artifacts/models.json")
FIXTURE = Path("tests/fixtures/ml_contract_vectors.json")


def _bmi_input(experiment, domains, target: float) -> dict:
    lower, upper = domains["altura"]
    w_lower, w_upper = domains["peso"]
    heights = [175.0, lower, upper, *experiment.train_features["altura"].tolist()]
    for height in heights:
        if not lower <= height <= upper:
            continue
        meters = height / 100
        denominator = meters * meters
        nominal = target * denominator
        for weight in (nominal, math.nextafter(nominal, -math.inf), math.nextafter(nominal, math.inf)):
            if w_lower <= weight <= w_upper and weight / denominator == target:
                return {"peso": weight, "altura": height}
    raise ValueError(f"Fronteira de IMC {target} sem combinação de entrada representável")


def build_vectors(path: Path = ARTIFACT) -> dict:
    artifact = load_artifact(path)
    if not validate_artifact(artifact):
        raise ValueError("Artefato de referência inválido")
    experiments = {
        scenario: run_experiment(scenario, Path("datasets") / dataset)
        for scenario, dataset in SCENARIOS.items()
    }
    multi, simple = "linear-multivariada", "linear-imc"
    vectors = []

    def valid(name, scenario, model, inputs, **extra):
        pipeline = experiments[scenario].models[model]
        frame = pd.DataFrame([inputs], columns=INPUT_FIELDS[model])
        expected = float(pipeline.predict(frame)[0])
        vectors.append({
            "id": name, "scenarioId": scenario, "modelId": model, "inputs": inputs,
            "expected": {"ok": True, "scenarioId": scenario, "modelId": model, "prediction": expected},
            **extra,
        })

    def invalid(name, code, field=None, *, inputs=None, scenario="com-sinal", model=multi, **extra):
        vectors.append({
            "id": name, "scenarioId": scenario, "modelId": model, "inputs": inputs,
            "expected": {"ok": False, "error": {"code": code, "field": field}},
            **extra,
        })

    example = {"idade": 42, "peso": 79.25, "altura": 173.75, "genero": "F"}
    for scenario in SCENARIOS:
        multi_domains = artifact["scenarios"][scenario]["models"][multi]["domains"]
        simple_domains = artifact["scenarios"][scenario]["models"][simple]["domains"]
        valid(f"{scenario}-categoria-f", scenario, multi, example)
        valid(f"{scenario}-categoria-m-chave-permutada", scenario, multi, {"genero": "M", "altura": 173.75, "peso": 79.25, "idade": 42})
        valid(f"{scenario}-imc-decimal", scenario, simple, {"peso": 79.25, "altura": 173.75})
        for field, (lower, upper) in multi_domains.items():
            step = 1 if field == "idade" else None
            before = lower - step if step else math.nextafter(lower, -math.inf)
            after = upper + step if step else math.nextafter(upper, math.inf)
            valid(f"{scenario}-{field}-min", scenario, multi, {**example, field: lower})
            valid(f"{scenario}-{field}-max", scenario, multi, {**example, field: upper})
            invalid(f"{scenario}-{field}-abaixo", "OUT_OF_DOMAIN", field, scenario=scenario, inputs={**example, field: before})
            invalid(f"{scenario}-{field}-acima", "OUT_OF_DOMAIN", field, scenario=scenario, inputs={**example, field: after})
        lo, hi = simple_domains["imc"]
        for label, boundary, outside in (("min", lo, -math.inf), ("max", hi, math.inf)):
            inside = hi if label == "min" else lo
            valid(f"{scenario}-imc-{label}", scenario, simple, _bmi_input(experiments[scenario], simple_domains, boundary), expectedImc=boundary)
            neighbor = math.nextafter(boundary, inside)
            valid(f"{scenario}-imc-{label}-dentro", scenario, simple, _bmi_input(experiments[scenario], simple_domains, neighbor), expectedImc=neighbor)
            neighbor = math.nextafter(boundary, outside)
            invalid(f"{scenario}-imc-{label}-fora", "OUT_OF_DOMAIN", "imc", scenario=scenario, model=simple,
                    inputs=_bmi_input(experiments[scenario], simple_domains, neighbor), expectedImc=neighbor)

    invalid("sem-cenario", "UNKNOWN_SCENARIO", scenario="outro", model="outro", inputs=[])
    invalid("sem-modelo", "UNKNOWN_MODEL", model="outro", inputs=[])
    invalid("objeto-invalido", "INVALID_INPUT", inputs=[])
    invalid("ausente-antes-de-extra", "MISSING_FIELD", "peso", inputs={"altura": 171, "idade": 40, "a": 1})
    invalid("extra-ordenado", "UNEXPECTED_FIELD", "z", inputs={**example, "😀": 2, "z": 1, "idade": None})
    for label, value in (("booleano", True), ("texto", "79.25"), ("null", None), ("objeto", {}), ("array", [])):
        invalid(label, "INVALID_TYPE", "peso", inputs={**example, "peso": value})
    invalid("idade-fracionaria", "INVALID_TYPE", "idade", inputs={**example, "idade": 42.5})
    invalid("categoria", "UNKNOWN_CATEGORY", "genero", inputs={**example, "genero": "f", "peso": 0})
    invalid("altura-zero", "OUT_OF_DOMAIN", "altura", model=simple, inputs={"peso": 90, "altura": 0})
    invalid("tipo-antes-de-finitude", "INVALID_TYPE", "altura", inputs={**example, "altura": "180", "peso": {"specialNumber": "NaN"}})
    for label, marker in (("nan", "NaN"), ("infinity", "Infinity"), ("menos-infinity", "-Infinity"), ("overflow", "1e400")):
        invalid(label, "NON_FINITE", "peso", inputs={**example, "peso": {"specialNumber": marker}})
    invalid("inteiro-python-overflow", "NON_FINITE", "idade", inputs={**example, "idade": {"specialNumber": "integerOverflow"}})
    for mutation in ("wrongVersion", "wrongDimensions", "wrongOrder", "missingMetadata", "nonFiniteCoefficient"):
        invalid(mutation, "INVALID_ARTIFACT", scenario="outro", model="outro", inputs=[], artifactMutation=mutation)
    invalid("previsao-nao-finita", "NON_FINITE", "prediction", inputs=example, artifactMutation="overflowPrediction")
    # Keep original key order in inputs for the permuted case as a portable array.
    for vector in vectors:
        if vector["id"].endswith("chave-permutada"):
            vector["inputKeyOrder"] = list(vector["inputs"])
    return {
        "schemaVersion": SCHEMA_VERSION, "contractId": CONTRACT_ID,
        "artifact": {"path": ARTIFACT.as_posix(), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()},
        "vectors": vectors,
    }


if __name__ == "__main__":
    write_json(FIXTURE, build_vectors())
