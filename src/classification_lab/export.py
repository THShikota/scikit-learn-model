"""Export a deterministic classification snapshot and its provenance."""

import json
import platform
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

from regression_lab.serialization import write_bytes

from .contract import validate_artifact
from .data import generate_csv
from .schema import (
    BASELINE, CLASSES, CONTRACT_ID, DEFAULT_THRESHOLD, GENERATOR, INPUTS, LABELS,
    LOGISTIC, LOGISTIC_PARAMS, NOTICE, PROTOCOL, SCENARIOS, SCHEMA_VERSION,
)
from .training import run_experiment

BASE_REVISION = "6ad0e31abdb92ace05fa67ed7152cea4a06fccee"


def source_hashes(path: Path) -> dict:
    return {file.name: sha256(file.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for file in sorted(path.glob("*.py"))}


def encode_snapshot(value: dict) -> bytes:
    content = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return (content + "\n").encode("utf-8")


def write_snapshot(path: Path, value: dict):
    write_bytes(path, encode_snapshot(value))


def build_artifact(datasets: Path):
    results = {name: run_experiment(datasets / filename) for name, filename in SCENARIOS.items()}
    scenarios = {}
    for name, result in results.items():
        if result.dataset_hash != sha256(generate_csv(name)).hexdigest():
            raise ValueError("Dataset de classificação diverge do gerador fixado")
        fitted = result.models[LOGISTIC]
        columns = fitted.named_steps["columntransformer"]
        scaler = columns.named_transformers_["numeric"]
        encoder = columns.named_transformers_["category"]
        predictor = fitted.named_steps["logisticregression"]
        baseline = result.models[BASELINE]
        if predictor.classes_.tolist() != CLASSES or baseline.classes_.tolist() != CLASSES:
            raise ValueError("Ordem de classes inesperada no pipeline")
        scenarios[name] = {
            "scenarioId": name, "datasetSha256": result.dataset_hash,
            "trainCount": len(result.train), "testCount": len(result.test),
            "classCounts": {str(label): int(result.frame.alvo_sintetico.eq(label).sum()) for label in CLASSES},
            "models": {
                BASELINE: {"probability": float(baseline.class_prior_[1])},
                LOGISTIC: {"means": scaler.mean_.tolist(), "scales": scaler.scale_.tolist(),
                           "featureOrder": columns.get_feature_names_out().tolist(),
                           "referenceCategory": str(encoder.categories_[0][encoder.drop_idx_[0]]),
                           "intercept": float(predictor.intercept_[0]), "coefficients": predictor.coef_[0].tolist(),
                           "transform": "bmi-binary64-standard-scaler-drop-first-v1"},
            },
            "metrics": result.scores,
        }
    artifact = {
        "schemaVersion": SCHEMA_VERSION, "contractId": CONTRACT_ID, "notice": NOTICE,
        "inputs": INPUTS, "classOrder": CLASSES, "classLabels": LABELS,
        "defaultThreshold": DEFAULT_THRESHOLD, "thresholdRule": "probability >= threshold",
        "provenance": {
            "baseRevision": BASE_REVISION, "sourceHashes": source_hashes(Path(__file__).parent),
            "libraries": {"python": platform.python_version(), **{name: version(name) for name in ("numpy", "pandas", "scikit-learn", "scipy")}},
            "generator": GENERATOR, "protocol": PROTOCOL,
            "hyperparameters": {BASELINE: {"strategy": "prior"}, LOGISTIC: LOGISTIC_PARAMS},
        },
        "scenarios": scenarios,
    }
    if not validate_artifact(artifact):
        raise ValueError("Parâmetros de classificação incompatíveis com o contrato")
    return artifact, results
