import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

from classification_lab.training import evaluate
from regression_lab.serialization import read_json
from regression_lab.training import metrics


def _read(path):
    return read_json(Path(path).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def charts():
    return _read("artifacts/visualizations.json")


def test_provenance_and_exploration(charts):
    provenance = charts["provenance"]
    assert charts["schemaVersion"] == 1
    for group, path in (("regression", "artifacts/models.json"), ("classification", "artifacts/classification.json")):
        assert provenance[group]["artifactSha256"] == hashlib.sha256(Path(path).read_bytes()).hexdigest()
        assert provenance[group]["datasets"] == {k: v["datasetSha256"] for k, v in _read(path)["scenarios"].items()}
        for data in charts["exploration"][group].values():
            total = data["split"]["count"]
            assert data["split"]["partition"] == "train"
            assert sum(data["categoryCounts"].values()) == total
            for hist in data["histograms"].values():
                assert sum(hist["counts"]) == total
            sample = data["scatter"]
            assert len(sample["rows"]) == sample["sampling"]["visualCount"] == 240
            assert sample["sampling"]["populationCount"] == total
            assert all(len(row) == len(sample["columns"]) for row in sample["rows"])
            corr = data["correlation"]
            target_index = corr["columns"].index(corr["target"])
            for column, row in zip(corr["columns"], corr["values"], strict=True):
                assert corr["withTarget"][column] == row[target_index]
            assert np.asarray(corr["values"]) == pytest.approx(np.asarray(corr["values"]).T)


def test_regression_series_match_approved_metrics(charts):
    for data in charts["regression"].values():
        assert data["split"]["partition"] == "test"
        imc_fit = data["imcFit"]
        assert imc_fit["x"] == [min(data["imc"]), max(data["imc"])]
        for item in data["models"].values():
            observed, predicted = map(np.array, (data["observed"], item["prediction"]))
            assert len(predicted) == data["split"]["count"] == 250
            assert item["residual"] == pytest.approx(observed - predicted)
            assert sum(item["residualHistogram"]["counts"]) == len(predicted)
            assert metrics(observed, predicted) == pytest.approx(item["metrics"]["test"])
            assert len(item["metrics"]["folds"]) == 5


def test_classification_series_match_scikit_learn(charts):
    for data in charts["classification"].values():
        for item in data["models"].values():
            probabilities = []
            labels = []
            for score, count0, count1 in item["thresholdCounts"]["rows"]:
                probabilities.extend([score] * (count0 + count1))
                labels.extend([0] * count0 + [1] * count1)
            count = len(labels)
            assert count == data["split"]["count"] == 500
            assert sum(sum(row) for row in item["distribution"]["countsByClass"]) == count
            assert sum(bin_["count"] for bin_ in item["calibration"]) == count
            actual = evaluate(labels, probabilities)
            assert actual.pop("confusionMatrix") == item["metrics"]["test"]["confusionMatrix"]
            assert actual == pytest.approx({k: v for k, v in item["metrics"]["test"].items() if k != "confusionMatrix"})
            fpr, tpr, thresholds = roc_curve(labels, probabilities, drop_intermediate=False)
            assert item["roc"]["threshold"][0] is None
            assert item["roc"]["threshold"][1:] == pytest.approx(thresholds[1:])
            assert item["roc"]["fpr"] == pytest.approx(fpr)
            assert item["roc"]["tpr"] == pytest.approx(tpr)
            precision, recall, thresholds = precision_recall_curve(labels, probabilities)
            pr = item["precisionRecall"]
            assert pr["threshold"][-1] is None and pr["threshold"][:-1] == pytest.approx(thresholds)
            assert pr["precision"] == pytest.approx(precision) and pr["recall"] == pytest.approx(recall)
            fraction, mean = calibration_curve(labels, probabilities, n_bins=10)
            bins = [row for row in item["calibration"] if row["count"]]
            assert [row["meanProbability"] for row in bins] == pytest.approx(mean)
            assert [row["observedFraction"] for row in bins] == pytest.approx(fraction)


@pytest.mark.parametrize("name", ("analise_exploratoria", "classificacao_sintetica"))
def test_evolution_notebooks_from_clean_kernel(name, tmp_path, monkeypatch):
    nbformat = pytest.importorskip("nbformat")
    nbclient = pytest.importorskip("nbclient")
    pytest.importorskip("ipykernel")
    source = Path("notebooks", f"{name}.ipynb")
    copy_path = tmp_path / source.name
    original = source.read_bytes()
    shutil.copyfile(source, copy_path)
    shutil.copytree("datasets", tmp_path / "datasets")
    (tmp_path / "artifacts").mkdir()
    shutil.copyfile("artifacts/models.json", tmp_path / "artifacts/models.json")
    kernel = tmp_path / "kernel"
    subprocess.run(
        [sys.executable, "-m", "ipykernel", "install", "--prefix", str(kernel), "--name", "ml-evolution-test"],
        check=True, capture_output=True, timeout=35,
    )
    monkeypatch.setenv("JUPYTER_PATH", str(kernel / "share" / "jupyter"))
    monkeypatch.setenv("JUPYTER_RUNTIME_DIR", str(tmp_path / "runtime"))
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "matplotlib"))
    monkeypatch.setenv("MPLBACKEND", "module://matplotlib_inline.backend_inline")
    notebook = nbformat.read(copy_path, as_version=4)
    code = [cell for cell in notebook.cells if cell.cell_type == "code"]
    assert all(not cell.outputs and cell.execution_count is None for cell in code)
    nbclient.NotebookClient(notebook, kernel_name="ml-evolution-test", timeout=90,
                            resources={"metadata": {"path": str(tmp_path)}}).execute()
    assert all(cell.execution_count for cell in code)
    assert any("image/png" in out.get("data", {}) for cell in code for out in cell.outputs)
    assert source.read_bytes() == original
