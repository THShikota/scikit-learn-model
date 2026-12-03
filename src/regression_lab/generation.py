"""Deterministic synthetic experiments, independent of the historical exercise."""

import csv
from io import StringIO
from pathlib import Path

from numpy.random import Generator, PCG64, SeedSequence

from .schema import CATEGORIES, COLUMNS, SCENARIOS, bmi
from .serialization import write_bytes

GENERATOR_VERSION = "1.0.0"
GENERATION_SEED = 42
RECORD_COUNT = 1000
SCENARIO_STREAMS = {"sem-sinal": 0, "com-sinal": 1}


def random_streams(seed: int, scenario: str) -> tuple[Generator, Generator]:
    attributes, target = SeedSequence([seed, SCENARIO_STREAMS[scenario]]).spawn(2)
    return Generator(PCG64(attributes)), Generator(PCG64(target))


def target_values(scenario: str, rows: list[tuple], rng: Generator) -> list[float]:
    if scenario == "sem-sinal":
        return rng.normal(30.0, 14.0, len(rows)).tolist()
    noise = rng.normal(0.0, 8.0, len(rows))
    return [
        30.0 + 0.45 * (age - 50) + 0.28 * (weight - 88)
        - 0.12 * (height - 172) + 1.7 * (bmi(weight, height) - 28)
        + 4.0 * (category == "M") + float(error)
        for (_, category, age, weight, height), error in zip(rows, noise, strict=True)
    ]


def generate_csv(scenario: str, seed: int = GENERATION_SEED) -> bytes:
    attributes, target = random_streams(seed, scenario)
    ages = attributes.integers(18, 83, RECORD_COUNT)
    weights = attributes.integers(4400, 13201, RECORD_COUNT)
    heights = attributes.integers(14000, 20501, RECORD_COUNT)
    category_indices = attributes.integers(0, 2, RECORD_COUNT)
    rows = [
        (index, CATEGORIES[int(category)], int(age), int(weight) / 100, int(height) / 100)
        for index, (age, weight, height, category) in enumerate(
            zip(ages, weights, heights, category_indices, strict=True), 1
        )
    ]
    if len({row[1:] for row in rows}) != len(rows):
        raise ValueError("O gerador produziu combinações de atributos repetidas")
    buffer = StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(COLUMNS)
    for (identifier, category, age, weight, height), outcome in zip(
        rows, target_values(scenario, rows, target), strict=True
    ):
        writer.writerow((identifier, category, age, f"{weight:.2f}", f"{height:.2f}", f"{outcome:.10f}"))
    return buffer.getvalue().encode("utf-8")


def generate_datasets(directory: Path, seed: int = GENERATION_SEED) -> None:
    for scenario, name in SCENARIOS.items():
        write_bytes(directory / name, generate_csv(scenario, seed))
