"""Local CLI for classification and visualization artifacts."""

import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path

from regression_lab.serialization import read_json

from .contract import predict, validate_artifact
from .schema import SCENARIOS


def _read(path):
    try:
        return read_json(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, RecursionError):
        return None


def main(argv=None):
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    for action in ("generate", "validate", "export"):
        command = sub.add_parser(action)
        command.add_argument("--datasets", type=Path, default=Path("datasets"))
        if action == "export":
            command.add_argument("--output", type=Path, default=Path("artifacts"))
            command.add_argument("--regression", type=Path, default=Path("artifacts/models.json"))
            command.add_argument("--fixture", type=Path, default=Path("tests/fixtures/classification_contract_vectors.json"))
    for action in ("predict", "evaluate"):
        command = sub.add_parser(action)
        command.add_argument("--artifact", type=Path, default=Path("artifacts/classification.json"))
        if action == "predict":
            command.add_argument("--scenario", required=True)
            command.add_argument("--model", required=True)
            command.add_argument("--inputs", type=Path, required=True)
            command.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args(argv)
    try:
        if args.command == "generate":
            from .data import generate_datasets

            generate_datasets(args.datasets)
        elif args.command == "validate":
            from .data import generate_csv, parse_dataset

            for name, filename in SCENARIOS.items():
                content = (args.datasets / filename).read_bytes()
                if content != generate_csv(name):
                    raise ValueError(f"Dataset fora da referência: {name}")
                print(name, len(parse_dataset(content)))
        elif args.command == "export":
            from visualization_lab.export import build_visualizations

            from .export import build_artifact, encode_snapshot, write_snapshot
            from .vectors import build_vectors

            classification, results = build_artifact(args.datasets)
            digest = sha256(encode_snapshot(classification)).hexdigest()
            visuals = build_visualizations(args.datasets, args.regression, classification, digest, results)
            vectors = build_vectors(digest, results)
            write_snapshot(args.output / "classification.json", classification)
            write_snapshot(args.output / "visualizations.json", visuals)
            write_snapshot(args.fixture, vectors)
        elif args.command == "evaluate":
            artifact = _read(args.artifact)
            if not validate_artifact(artifact):
                raise ValueError("INVALID_ARTIFACT")
            print(json.dumps({name: entry["metrics"] for name, entry in artifact["scenarios"].items()}, allow_nan=False))
        else:
            result = predict(_read(args.artifact), args.scenario, args.model, _read(args.inputs), args.threshold)
            print(json.dumps(result, ensure_ascii=False, allow_nan=False))
            return 0 if result["ok"] else 1
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
