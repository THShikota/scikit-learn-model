"""Create independent expected predictions from the fitted sklearn pipelines."""

from itertools import product
from math import inf, nextafter

import pandas as pd

from .schema import BASELINE, CONTRACT_ID, DEFAULT_THRESHOLD, DOMAINS, FIELDS, LABELS, LOGISTIC, SCHEMA_VERSION


def build_vectors(artifact_hash, results):
    vectors = []
    example = dict(zip(FIELDS, (48, 78.5, 173.5, "M"), strict=True))

    def valid(identifier, scenario, model, inputs, threshold=None):
        reference = results[scenario].models[model]
        probability = float(reference.predict_proba(pd.DataFrame([inputs], columns=FIELDS))[0, 1])
        limit = DEFAULT_THRESHOLD if threshold is None else probability if threshold == "tie" else threshold
        class_id = int(probability >= limit)
        vector = {
            "id": identifier, "scenarioId": scenario, "modelId": model, "inputs": inputs,
            "expected": {"ok": True, "scenarioId": scenario, "modelId": model, "probability": probability,
                         "threshold": limit, "classId": class_id, "label": LABELS[class_id]},
        }
        if threshold is not None:
            vector["threshold"] = limit
        vectors.append(vector)

    def invalid(identifier, code, field=None, inputs=example, scenario="com-sinal", model=LOGISTIC, **extra):
        vectors.append({
            "id": identifier, "scenarioId": scenario, "modelId": model, "inputs": inputs,
            "expected": {"ok": False, "error": {"code": code, "field": field}}, **extra,
        })

    for scenario in results:
        valid(f"{scenario}-prior", scenario, BASELINE, example)
        valid(f"{scenario}-logistica", scenario, LOGISTIC, example)
        valid(f"{scenario}-prior-tie", scenario, BASELINE, example, "tie")
        valid(f"{scenario}-limiar-zero", scenario, LOGISTIC, example, 0)
        valid(f"{scenario}-limiar-um", scenario, LOGISTIC, example, 1)
    candidates = [dict(zip(FIELDS, record, strict=True)) for record in product(*DOMAINS.values(), ("F", "M"))]
    scored = results["com-sinal"].models[LOGISTIC].predict_proba(pd.DataFrame(candidates, columns=FIELDS))[:, 1]
    valid("menor-probabilidade-nos-cantos", "com-sinal", LOGISTIC, candidates[scored.argmin()])
    valid("maior-probabilidade-nos-cantos", "com-sinal", LOGISTIC, candidates[scored.argmax()])
    for name, (lower, upper) in DOMAINS.items():
        for value, direction, suffix in ((lower, -inf, "min"), (upper, inf, "max")):
            valid(f"{name}-{suffix}", "com-sinal", LOGISTIC, {**example, name: value})
            step = -1 if direction < 0 else 1
            outside = value + step if name == "idade" else nextafter(value, direction)
            invalid(f"{name}-fora-{suffix}", "OUT_OF_DOMAIN", name, {**example, name: outside})
    invalid("cenario", "UNKNOWN_SCENARIO", scenario="inválido", model="inválido")
    invalid("modelo", "UNKNOWN_MODEL", model="inválido")
    invalid("entrada", "INVALID_INPUT", inputs=[])
    invalid("ausente-antes-do-extra", "MISSING_FIELD", "altura", {k: v for k, v in {**example, "extra": 0}.items() if k != "altura"})
    invalid("extra-ordem-unicode", "UNEXPECTED_FIELD", "z", {**example, "á": 1, "z": 2})
    invalid("categoria", "UNKNOWN_CATEGORY", "genero", {**example, "genero": "m"})
    invalid("categoria-tipo", "INVALID_TYPE", "genero", {**example, "genero": True})
    invalid("booleano", "INVALID_TYPE", "peso", {**example, "peso": True})
    invalid("texto", "INVALID_TYPE", "peso", {**example, "peso": "78"})
    invalid("idade-fracionaria", "INVALID_TYPE", "idade", {**example, "idade": 45.3})
    invalid("limiar-tipo", "INVALID_TYPE", "threshold", threshold=False)
    invalid("limiar-fora", "OUT_OF_DOMAIN", "threshold", threshold=nextafter(1, inf))
    invalid("limiar-nao-finito", "NON_FINITE", "threshold", threshold={"specialNumber": "Infinity"})
    for special in ("NaN", "Infinity", "-Infinity", "integerOverflow"):
        invalid(f"peso-{special}", "NON_FINITE", "peso", {**example, "peso": {"specialNumber": special}})
    for mutation in ("wrongVersion", "missingModel", "wrongOrder", "zeroScale", "nonFiniteCoefficient"):
        invalid(mutation, "INVALID_ARTIFACT", scenario="inválido", artifactMutation=mutation)
    invalid("overflow-predicao", "NON_FINITE", "prediction", {**example, "idade": 79}, artifactMutation="overflowPrediction")
    return {"schemaVersion": SCHEMA_VERSION, "contractId": CONTRACT_ID, "artifactSha256": artifact_hash, "vectors": vectors}
