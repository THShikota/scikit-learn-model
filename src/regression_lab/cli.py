"""Local commands for the synthetic regression lab."""

import argparse
import json
import sys
from pathlib import Path

from .schema import SCENARIOS


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="regression-lab")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("generate", "validate", "train"):
        command = commands.add_parser(name)
        command.add_argument("--datasets", type=Path, default=Path("datasets"))
        if name == "train":
            command.add_argument("--artifact", type=Path, default=Path("artifacts/models.json"))
    for name in ("evaluate", "predict"):
        command = commands.add_parser(name)
        command.add_argument("--artifact", type=Path, default=Path("artifacts/models.json"))
        if name == "predict":
            command.add_argument("--scenario", required=True)
            command.add_argument("--model", required=True)
            command.add_argument("--inputs", required=True, type=Path, help="arquivo JSON com os atributos")
    args = parser.parse_args(argv)

    try:
        if args.command == "generate":
            from .generation import generate_datasets

            generate_datasets(args.datasets)
        elif args.command == "validate":
            from .data import load_dataset

            for scenario, filename in SCENARIOS.items():
                print(f"{scenario}: {len(load_dataset(args.datasets / filename))} registros")
        elif args.command == "train":
            from .export import train_and_export

            train_and_export(args.datasets, args.artifact)
            print(args.artifact)
        elif args.command == "evaluate":
            from .contract import load_artifact, validate_artifact

            artifact = load_artifact(args.artifact)
            if not validate_artifact(artifact):
                raise ValueError("INVALID_ARTIFACT")
            for name, scenario in artifact["scenarios"].items():
                for model in [scenario["baseline"], *scenario["models"].values()]:
                    print(json.dumps({"scenarioId": name, "modelId": model["modelId"], **model["metrics"]}, allow_nan=False))
        else:
            from .contract import load_artifact, predict
            from .serialization import read_json

            try:
                inputs = read_json(args.inputs.read_text(encoding="utf-8-sig"))
            except (OSError, ValueError, RecursionError):
                inputs = None
            result = predict(load_artifact(args.artifact), args.scenario, args.model, inputs)
            print(json.dumps(result, allow_nan=False))
            return 0 if result["ok"] else 1
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
