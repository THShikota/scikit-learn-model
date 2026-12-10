"""Stable identifiers and binary64 operations shared by training and inference."""

import math

from regression_lab.schema import CATEGORIES, bmi

NOTICE = "Experimento educacional com dados inteiramente sintéticos. Não representa diagnóstico, avaliação de risco ou recomendação médica."
CONTRACT_ID = "scikit-learn-model-5.4.C-classification"
SCHEMA_VERSION = 1
SCENARIOS = {"sem-sinal": "classificacao_sem_sinal.csv", "com-sinal": "classificacao_com_sinal.csv"}
FIELDS = ("idade", "peso", "altura", "genero")
NUMERIC = ("idade", "peso", "altura", "imc")
ORDER = (*NUMERIC, "genero_M")
BASELINE = "dummy-prior"
LOGISTIC = "logistic-regression"
MODELS = (BASELINE, LOGISTIC)
DEFAULT_THRESHOLD = 0.5
CLASSES = [0, 1]
LABELS = ["Classe negativa simulada", "Classe positiva simulada"]
UNITS = {"idade": "anos", "peso": "kg", "altura": "cm", "imc": "kg/m²"}
DOMAINS = {"idade": (21, 79), "peso": (48, 124), "altura": (145, 201)}
INPUTS = [
    {"field": "idade", "type": "integer", "unit": "anos", "range": list(DOMAINS["idade"])},
    {"field": "peso", "type": "number", "unit": "kg", "range": list(DOMAINS["peso"])},
    {"field": "altura", "type": "number", "unit": "cm", "range": list(DOMAINS["altura"])},
    {"field": "genero", "type": "string", "categories": list(CATEGORIES)},
]
GENERATOR = {"version": 1, "algorithm": "PCG64", "seed": 5401, "records": 2000}
PROTOCOL = {"testFraction": 0.25, "stratified": True, "splitSeed": 541, "folds": 5, "cvSeed": 542, "shuffle": True}
LOGISTIC_PARAMS = {
    "solver": "lbfgs", "C": 1.0, "l1_ratio": 0.0, "fit_intercept": True,
    "tol": 1e-8, "max_iter": 1000, "class_weight": None, "warm_start": False,
}


def sigmoid(logit: float) -> float:
    if logit >= 0:
        return 1.0 / (1.0 + math.exp(-logit))
    exp = math.exp(logit)
    return exp / (1.0 + exp)
