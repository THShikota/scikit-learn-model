"""Nomes, versões e transformação compartilhada pelos pipelines e pela inferência."""

import math

SCHEMA_VERSION = 1
CONTRACT_ID = "scikit-learn-model-5.2.3.B"
REFERENCE_SNAPSHOT = "reference-snapshot-v1"
DATASET_SCHEMA_VERSION = 1
SCENARIOS = {"sem-sinal": "sem_sinal.csv", "com-sinal": "com_sinal.csv"}
FEATURES = ("idade", "peso", "altura", "genero")
COLUMNS = ("id_registro", "genero", "idade", "peso", "altura", "alvo_sintetico")
CATEGORIES = ("F", "M")
INPUT_FIELDS = {"linear-multivariada": FEATURES, "linear-imc": ("peso", "altura")}
BASELINE = "baseline-media"


def bmi(weight: float, height: float) -> float:
    """Calculate the derived feature with a fixed binary64 operation order."""
    meters = height / 100.0
    denominator = meters * meters
    if height <= 0 or weight <= 0 or denominator == 0 or not math.isfinite(denominator):
        raise ValueError("Peso ou altura inválidos para o cálculo de IMC")
    value = weight / denominator
    if not math.isfinite(value):
        raise ValueError("IMC não finito")
    return value
