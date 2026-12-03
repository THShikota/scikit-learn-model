"""Read and validate version 1 of the synthetic CSV schema."""

import csv
import math
import re
from io import StringIO
from pathlib import Path

import pandas as pd

from .schema import CATEGORIES, COLUMNS, FEATURES

INTEGER = re.compile(r"[0-9]+")
REAL = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
MAX_EXACT_INTEGER = 2**53 - 1


def _record(fields: dict[str, str]) -> tuple:
    identifier, category, age, weight, height, target = (fields[col] for col in COLUMNS)
    if not all(INTEGER.fullmatch(value) for value in (identifier, age)):
        raise ValueError("id_registro e idade devem ser inteiros positivos")
    integers = int(identifier), int(age)
    if not all(0 < value <= MAX_EXACT_INTEGER for value in integers):
        raise ValueError("id_registro ou idade fora do intervalo inteiro exato")
    if category not in CATEGORIES:
        raise ValueError("Categoria sintética desconhecida")
    if not all(REAL.fullmatch(value) for value in (weight, height, target)):
        raise ValueError("Peso, altura e alvo devem ser números reais")
    numbers = float(weight), float(height), float(target)
    if not all(map(math.isfinite, numbers)) or numbers[0] <= 0 or numbers[1] <= 0:
        raise ValueError("Números devem ser finitos e peso e altura devem ser positivos")
    return integers[0], category, integers[1], *numbers


def parse_dataset(content: bytes) -> pd.DataFrame:
    records = []
    try:
        reader = csv.reader(StringIO(content.decode("utf-8-sig"), newline=""), strict=True)
        header = next(reader, [])
        if len(header) != len(COLUMNS) or set(header) != set(COLUMNS):
            raise ValueError("Cabeçalho ausente, repetido ou incompatível")
        for row in reader:
            if len(row) != len(header) or any(not field for field in row):
                raise ValueError(f"Linha {reader.line_num}: quantidade de campos incorreta ou campo vazio")
            try:
                records.append(_record(dict(zip(header, row, strict=True))))
            except ValueError as error:
                raise ValueError(f"Linha {reader.line_num}: {error}") from error
    except (UnicodeDecodeError, csv.Error) as error:
        raise ValueError("CSV inválido. Use UTF-8 e campos separados por vírgula.") from error
    if not records:
        raise ValueError("CSV sem registros")
    frame = pd.DataFrame(records, columns=COLUMNS)
    if frame["id_registro"].duplicated().any():
        raise ValueError("id_registro repetido")
    if frame.duplicated(subset=list(FEATURES)).any():
        raise ValueError("Atributos repetidos. Defina uma política de grupos antes de dividir.")
    return frame


def load_dataset(path: Path) -> pd.DataFrame:
    return parse_dataset(path.read_bytes())


def features_and_target(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    return frame.loc[:, list(FEATURES)], frame["alvo_sintetico"]
