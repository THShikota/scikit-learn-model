"""Generate and validate the two classification datasets."""

import csv
from io import StringIO
from pathlib import Path

from numpy.random import Generator, PCG64, SeedSequence

from regression_lab.data import parse_dataset as parse_tabular_dataset
from regression_lab.schema import COLUMNS
from regression_lab.serialization import write_bytes

from .schema import CATEGORIES, GENERATOR, SCENARIOS, bmi, sigmoid


def generate_csv(scenario: str) -> bytes:
    if scenario not in SCENARIOS:
        raise ValueError("Cenário de classificação desconhecido")
    index = int(scenario == "com-sinal")
    attribute_seed, target_seed = SeedSequence([GENERATOR["seed"], index]).spawn(2)
    attributes = Generator(PCG64(attribute_seed))
    target = Generator(PCG64(target_seed))
    size = GENERATOR["records"]
    ages = attributes.integers(21, 80, size)
    weights = attributes.integers(4800, 12401, size)
    heights = attributes.integers(14500, 20101, size)
    categories = attributes.integers(0, 2, size)
    output = StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(COLUMNS)
    for identifier, (age, weight_cents, height_cents, category, draw) in enumerate(
        zip(ages, weights, heights, categories, target.random(size), strict=True), 1
    ):
        weight, height = int(weight_cents) / 100, int(height_cents) / 100
        logit = -0.25 + 0.035 * (int(age) - 50) + 0.10 * (bmi(weight, height) - 28) - 0.018 * (height - 173) + 0.55 * int(category)
        probability = sigmoid(logit) if index else 0.5
        writer.writerow((identifier, CATEGORIES[category], age, f"{weight:.2f}", f"{height:.2f}", int(draw < probability)))
    return output.getvalue().encode("utf-8")


def parse_dataset(content: bytes):
    frame = parse_tabular_dataset(content)
    target = frame["alvo_sintetico"]
    if set(target) != {0, 1}:
        raise ValueError("O alvo deve conter as duas classes binárias 0 e 1")
    return frame.assign(alvo_sintetico=target.astype("int64"))


def generate_datasets(directory: Path) -> None:
    for scenario, filename in SCENARIOS.items():
        content = generate_csv(scenario)
        parse_dataset(content)
        write_bytes(directory / filename, content)
