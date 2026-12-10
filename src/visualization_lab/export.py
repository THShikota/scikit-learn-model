"""Assemble consumer-independent groups of chart data."""

from hashlib import sha256
from pathlib import Path

from classification_lab.export import BASE_REVISION, source_hashes
from classification_lab.schema import NOTICE, PROTOCOL
from regression_lab.contract import load_artifact, validate_artifact
from regression_lab.schema import SCENARIOS

from .series import AXES, classification_series, exploratory, regression_series

REGRESSION_SHA256 = "74113ee8838f4b4e8c8b15cabb04dd03f81ee56eb0d875b580eb2ce9f006fa87"


def build_visualizations(datasets: Path, regression_path: Path, classification, classification_hash, results):
    regression_hash = sha256(regression_path.read_bytes()).hexdigest()
    snapshot = load_artifact(regression_path)
    if regression_hash != REGRESSION_SHA256 or not validate_artifact(snapshot):
        raise ValueError("Snapshot de regressão aprovado não encontrado")
    split_seed = snapshot["protocol"]["splitSeed"]
    regression, classification_charts = {}, {}
    exploration = {"regression": {}, "classification": {}}
    for scenario, filename in SCENARIOS.items():
        approved = snapshot["scenarios"][scenario]
        overview, series = regression_series((datasets / filename).read_bytes(), approved, split_seed)
        exploration["regression"][scenario] = overview
        regression[scenario] = series
        experiment = results[scenario]
        exploration["classification"][scenario] = exploratory(
            experiment.frame, experiment.train, PROTOCOL["splitSeed"], classification=True
        )
        classification_charts[scenario] = classification_series(experiment, PROTOCOL["splitSeed"])
    return {
        "schemaVersion": 1, "contractId": "scikit-learn-model-5.4.C-visualizations", "notice": NOTICE,
        "provenance": {
            "baseRevision": BASE_REVISION, "sourceHashes": source_hashes(Path(__file__).parent),
            "regression": {
                "artifactSha256": regression_hash, "contractId": snapshot["contractId"],
                "datasets": {name: scenario["datasetSha256"] for name, scenario in snapshot["scenarios"].items()},
                "protocol": snapshot["protocol"],
            },
            "classification": {
                "artifactSha256": classification_hash, "contractId": classification["contractId"],
                "datasets": {name: result.dataset_hash for name, result in results.items()},
                "protocol": classification["provenance"]["protocol"],
            },
        },
        "axes": AXES,
        "seriesAxes": {
            "histogram": ["selectedField", "count"], "scatter": ["selectedField", "selectedField"],
            "observedVsPredicted": ["prediction", "alvo_sintetico"],
            "residualVsPredicted": ["prediction", "residual"], "residualHistogram": ["residual", "count"],
            "imcFit": ["imc", "alvo_sintetico"], "roc": ["fpr", "tpr"], "precisionRecall": ["recall", "precision"],
            "distribution": ["probability", "count"], "calibration": ["probability", "observedFraction"],
            "metricsByFold": ["fold", "metric"],
        },
        "exploration": exploration, "regression": regression, "classification": classification_charts,
    }
