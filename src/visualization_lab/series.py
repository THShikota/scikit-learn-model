"""Build aligned series from training data and evaluated holdouts."""

import json
from hashlib import sha256

import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve

from classification_lab.modeling import with_bmi
from classification_lab.schema import LABELS, UNITS
from regression_lab.data import features_and_target, parse_dataset
from regression_lab.schema import BASELINE
from regression_lab.training import make_partitions, metrics

VISUAL_SEED = 543
VISUAL_SAMPLE_SIZE = 240
AXES = {
    **{name: {"label": name, "unit": unit} for name, unit in UNITS.items()},
    "genero": {"label": "Categoria sintética", "unit": None},
    "alvo_sintetico": {"label": "Índice sintético", "unit": None},
    "classe": {"label": "Classe simulada", "unit": None},
    "prediction": {"label": "Índice predito", "unit": None},
    "residual": {"label": "Observado menos predito", "unit": None},
    "count": {"label": "Contagem", "unit": "observações"},
    "probability": {"label": "Probabilidade estimada da classe sintética", "unit": None},
    "fpr": {"label": "Taxa de falsos positivos", "unit": None},
    "tpr": {"label": "Taxa de verdadeiros positivos", "unit": None},
    "recall": {"label": "Recall da classe 1", "unit": None},
    "precision": {"label": "Precisão da classe 1", "unit": None},
    "observedFraction": {"label": "Fração observada da classe 1", "unit": None},
    "fold": {"label": "Fold", "unit": None},
}


def split_reference(indices, partition, seed):
    content = json.dumps(list(map(int, indices)), separators=(",", ":")).encode()
    return {"partition": partition, "count": len(indices), "seed": seed, "positionsSha256": sha256(content).hexdigest()}


def histogram(values, bins=10):
    counts, edges = np.histogram(values, bins=bins)
    return {"edges": edges.tolist(), "counts": counts.tolist()}


def exploratory(frame, indices, split_seed, classification=False):
    train = with_bmi(frame.iloc[indices])
    target = "classe" if classification else "alvo_sintetico"
    train = train.rename(columns={"alvo_sintetico": target})
    numeric = list(UNITS)
    corr_frame = train[numeric + [target]].assign(genero_M=train.genero.eq("M").astype(int))
    correlation = corr_frame.corr().astype(object)
    correlation = correlation.where(correlation.notna(), None)
    rng = np.random.Generator(np.random.PCG64(VISUAL_SEED))
    count = min(VISUAL_SAMPLE_SIZE, len(train))
    sampled = np.sort(rng.choice(len(train), count, replace=False))
    columns = [*numeric, "genero", target]
    return {
        "split": split_reference(indices, "train", split_seed),
        "histograms": {name: histogram(train[name]) for name in numeric},
        "categoryCounts": {label: int(train.genero.eq(label).sum()) for label in ("F", "M")},
        "correlation": {"method": "pearson", "columns": correlation.columns.tolist(), "values": correlation.values.tolist(),
                        "target": target, "withTarget": correlation[target].to_dict(), "categoryEncoding": {"F": 0, "M": 1}},
        "scatter": {
            "columns": columns, "rows": [list(row) for row in train.iloc[sampled][columns].itertuples(index=False, name=None)],
            "sampling": {"method": "PCG64 without replacement; sorted by training position", "seed": VISUAL_SEED,
                         "visualCount": count, "populationCount": len(train)},
        },
    }


def regression_series(content, reference, split_seed):
    if sha256(content).hexdigest() != reference["datasetSha256"]:
        raise ValueError("Dataset diverge do snapshot de regressão")
    frame = parse_dataset(content)
    x, y = features_and_target(frame)
    train, test, _ = make_partitions(len(frame))
    x_test = with_bmi(x.iloc[test]).assign(genero_M=lambda df: df.genero.eq("M").astype(int))
    observed = y.iloc[test].to_numpy()
    predictions = {}
    for name, fitted in [(BASELINE, reference["baseline"]), *reference["models"].items()]:
        if name == BASELINE:
            predicted = np.full(len(test), fitted["constant"])
        else:
            predicted = x_test[fitted["transformedFeatures"]].to_numpy() @ fitted["coefficients"] + fitted["intercept"]
        measured = metrics(observed, predicted)
        if not all(np.isclose(value, fitted["metrics"]["test"][key], rtol=1e-9, atol=1e-9) for key, value in measured.items()):
            raise ValueError(f"Predições incompatíveis com métricas aprovadas: {name}")
        residual = observed - predicted
        predictions[name] = {
            "prediction": predicted.tolist(), "residual": residual.tolist(),
            "residualHistogram": histogram(residual), "metrics": fitted["metrics"],
        }
    imc = x_test["imc"].to_numpy()
    line_x = [float(imc.min()), float(imc.max())]
    linear = reference["models"]["linear-imc"]
    return exploratory(frame, train, split_seed), {
        "split": split_reference(test, "test", split_seed),
        "observed": observed.tolist(), "imc": imc.tolist(), "models": predictions,
        "imcFit": {"x": line_x, "prediction": [linear["intercept"] + linear["coefficients"][0] * v for v in line_x]},
        "sampling": {"method": "all", "visualCount": len(test), "populationCount": len(test)},
    }


def probability_series(target, probability):
    y = np.asarray(target)
    fpr, tpr, roc_thresholds = roc_curve(y, probability, pos_label=1, drop_intermediate=False)
    precision, recall, pr_thresholds = precision_recall_curve(y, probability, pos_label=1)
    edges = np.linspace(0, 1, 11)
    bins = np.searchsorted(edges[1:-1], probability)
    calibration = []
    for index, (lower, upper) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        mask = bins == index
        count = int(mask.sum())
        calibration.append({
            "lower": float(lower), "upper": float(upper), "count": count,
            "meanProbability": float(probability[mask].mean()) if count else None,
            "observedFraction": float(y[mask].mean()) if count else None,
        })
    unique, inverse = np.unique(probability, return_inverse=True)
    counts = np.zeros((len(unique), 2), dtype=np.int64)
    np.add.at(counts, (inverse, y), 1)
    return {
        "roc": {"fpr": fpr.tolist(), "tpr": tpr.tolist(),
                "threshold": [float(value) if np.isfinite(value) else None for value in roc_thresholds]},
        "precisionRecall": {"precision": precision.tolist(), "recall": recall.tolist(), "threshold": [*pr_thresholds.tolist(), None]},
        "distribution": {"edges": edges.tolist(), "countsByClass": [histogram(probability[y == cls], edges)["counts"] for cls in (0, 1)]},
        "calibration": calibration,
        "thresholdCounts": {"columns": ["probability", "countClass0", "countClass1"],
                            "rows": [[float(score), *row.tolist()] for score, row in zip(unique, counts, strict=True)]},
    }


def classification_series(experiment, split_seed):
    target = experiment.frame.alvo_sintetico.iloc[experiment.test]
    return {
        "split": split_reference(experiment.test, "test", split_seed),
        "classLabels": LABELS,
        "classOrder": [0, 1],
        "sampling": {"method": "all", "visualCount": len(target), "populationCount": len(target)},
        "models": {name: {"metrics": experiment.scores[name], **probability_series(target, probabilities)}
                   for name, probabilities in experiment.test_probabilities.items()},
    }
