"""Extract and export a portable snapshot from fitted scikit-learn models."""

import platform
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

from .contract import MODEL_SCHEMA, validate_artifact
from .generation import GENERATION_SEED, GENERATOR_VERSION, SCENARIO_STREAMS, generate_csv
from .schema import BASELINE, CONTRACT_ID, DATASET_SCHEMA_VERSION, REFERENCE_SNAPSHOT, SCENARIOS, SCHEMA_VERSION
from .serialization import write_json
from .training import CV_SEED, N_FOLDS, SPLIT_SEED, TEST_SIZE, Experiment, run_experiment, train_domains

BASE_REVISION = "69a5dd90fcd2bb1cfd72ca788ef1a47809c92eb0"
LIMITATIONS = "Laboratório educacional com alvo artificial, sem finalidade médica. Limites marginais do treino não garantem suporte para todas as combinações."


def source_identity() -> dict:
    source = Path(__file__).parent
    hashes = {
        path.name: sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for path in sorted(source.glob("*.py"))
    }
    return {
        "baseRevision": BASE_REVISION,
        "state": REFERENCE_SNAPSHOT,
        "hashFormat": "sha256-utf8-lf",
        "sourceFiles": hashes,
    }


def _model_snapshot(experiment: Experiment, name: str, domains: dict) -> dict:
    pipeline = experiment.models[name]
    preprocessing = pipeline.named_steps["features"]
    regressor = pipeline.named_steps["regressor"]
    schema = MODEL_SCHEMA[name]
    order = list(preprocessing.get_feature_names_out())
    snapshot = {
        "modelId": name,
        "inputs": [dict(field) for field in schema["inputs"]],
        "domains": {key: domains[key] for key in schema["domainKeys"]},
        "transformedFeatures": order,
        "transformation": schema["transformation"],
        "coefficients": regressor.coef_.tolist(),
        "intercept": float(regressor.intercept_),
        "rank": int(regressor.rank_),
        "metrics": experiment.metrics[name],
        "testResiduals": experiment.test_residuals[name],
    }
    if name == "linear-multivariada":
        encoder = preprocessing.named_transformers_["categoria"]
        categories = encoder.categories_[0].tolist()
        snapshot.update({
            "categories": categories,
            "referenceCategory": categories[encoder.drop_idx_[0]],
            "unknownCategory": encoder.handle_unknown,
        })
    return snapshot


def build_artifact(experiments: dict[str, Experiment]) -> dict:
    scenarios = {}
    for name, result in experiments.items():
        if sha256(generate_csv(name)).hexdigest() != result.dataset_hash:
            raise ValueError("O dataset não corresponde ao gerador e à semente de referência")
        domains = train_domains(result)
        scenarios[name] = {
            "scenarioId": name,
            "datasetSha256": result.dataset_hash,
            "generatorStream": SCENARIO_STREAMS[name],
            "trainSize": result.train_size,
            "testSize": result.test_size,
            "foldSizes": result.fold_sizes,
            "models": {model: _model_snapshot(result, model, domains) for model in MODEL_SCHEMA},
            "baseline": {
                "modelId": BASELINE,
                "strategy": "mean",
                "constant": float(result.models[BASELINE].constant_.item()),
                "metrics": result.metrics[BASELINE],
                "testResiduals": result.test_residuals[BASELINE],
            },
        }
    artifact = {
        "schemaVersion": SCHEMA_VERSION,
        "contractId": CONTRACT_ID,
        "datasetSchemaVersion": DATASET_SCHEMA_VERSION,
        "generator": {"version": GENERATOR_VERSION, "algorithm": "PCG64", "seed": GENERATION_SEED},
        "code": source_identity(),
        "libraries": {"python": platform.python_version(), **{
            key: version(key) for key in ("numpy", "pandas", "scikit-learn", "scipy")
        }},
        "protocol": {
            "testFraction": TEST_SIZE, "splitSeed": SPLIT_SEED, "shuffle": True,
            "crossValidation": {"method": "KFold", "folds": N_FOLDS, "shuffle": True, "seed": CV_SEED},
        },
        "limitations": LIMITATIONS,
        "scenarios": scenarios,
    }
    if not validate_artifact(artifact):
        raise ValueError("Snapshot de treinamento incompatível com o contrato")
    return artifact


def train_and_export(datasets: Path, destination: Path) -> tuple[dict, dict[str, Experiment]]:
    experiments = {name: run_experiment(name, datasets / filename) for name, filename in SCENARIOS.items()}
    artifact = build_artifact(experiments)
    write_json(destination, artifact)
    return artifact, experiments
