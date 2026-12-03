import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from regression_lab.contract import load_artifact, predict, validate_artifact
from regression_lab.schema import SCENARIOS


@pytest.mark.parametrize(("source", "expected"), [
    ('{"peso":1e400,"altura":175}', {"code": "NON_FINITE", "field": "peso"}),
    ('{"peso":NaN,"altura":175}', {"code": "INVALID_INPUT", "field": None}),
    ('{"peso":Infinity,"altura":175}', {"code": "INVALID_INPUT", "field": None}),
    ('{"peso":78,"peso":79,"altura":175}', {"code": "INVALID_INPUT", "field": None}),
    ('{"peso":', {"code": "INVALID_INPUT", "field": None}),
])
def test_cli_predict_reports_invalid_json_and_binary64_overflow(tmp_path, source, expected):
    path = tmp_path / "inputs.json"
    path.write_text(source, encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-m", "regression_lab.cli", "predict", "--scenario", "com-sinal",
         "--model", "linear-imc", "--inputs", str(path)],
        capture_output=True, text=True, encoding="utf-8", timeout=10,
    )
    assert result.returncode == 1
    assert result.stderr == ""
    assert json.loads(result.stdout) == {"ok": False, "error": expected}


def _run(*args):
    return subprocess.run(
        [sys.executable, "-m", "regression_lab.cli", *map(str, args)],
        check=True, capture_output=True, text=True, encoding="utf-8", timeout=90,
    ).stdout


def test_local_cli_generates_validates_trains_and_regenerates(tmp_path):
    datasets = tmp_path / "datasets"
    artifact = tmp_path / "models.json"
    _run("generate", "--datasets", datasets)
    assert {path.name for path in datasets.iterdir()} == set(SCENARIOS.values())
    assert _run("validate", "--datasets", datasets).count("1000 registros") == 2
    _run("train", "--datasets", datasets, "--artifact", artifact)
    content = artifact.read_bytes()
    trained = load_artifact(artifact)
    assert validate_artifact(trained)
    assert trained["scenarios"].keys() == SCENARIOS.keys()
    _run("train", "--datasets", datasets, "--artifact", artifact)
    assert artifact.read_bytes() == content
    rows = [json.loads(row) for row in _run("evaluate", "--artifact", artifact).splitlines()]
    assert len(rows) == 6 and all(len(row["folds"]) == 5 for row in rows)
    inputs = {"idade": 42, "peso": 79.25, "altura": 173.75, "genero": "F"}
    input_path = tmp_path / "inputs.json"
    input_path.write_text(json.dumps(inputs), encoding="utf-8")
    result = json.loads(_run("predict", "--scenario", "com-sinal", "--model", "linear-multivariada",
                             "--artifact", artifact, "--inputs", input_path))
    assert result["ok"] is True
    assert result == predict(trained, "com-sinal", "linear-multivariada", inputs)


def test_exported_schema_does_not_share_mutable_input_fields():
    from regression_lab.export import build_artifact
    from regression_lab.training import run_experiment

    experiments = {
        name: run_experiment(name, Path("datasets") / file)
        for name, file in SCENARIOS.items()
    }
    artifact = build_artifact(experiments)
    artifact["scenarios"]["sem-sinal"]["models"]["linear-imc"]["inputs"][0]["unit"] = "invalid"
    assert not validate_artifact(artifact)
    assert validate_artifact(build_artifact(experiments))


def test_reference_retraining_is_numerically_equivalent(tmp_path):
    from regression_lab.export import train_and_export

    fixed = load_artifact(Path("artifacts/models.json"))
    assert validate_artifact(fixed)
    reproduced, _ = train_and_export(Path("datasets"), tmp_path / "models.json")
    tolerance = {"rel": 1e-9, "abs": 1e-9}
    assert reproduced["protocol"] == fixed["protocol"]
    assert reproduced["generator"] == fixed["generator"]
    for name, reference in fixed["scenarios"].items():
        actual = reproduced["scenarios"][name]
        for field in ("datasetSha256", "trainSize", "testSize", "foldSizes", "generatorStream"):
            assert actual[field] == reference[field]
        for expected in [reference["baseline"], *reference["models"].values()]:
            model_id = expected["modelId"]
            found = actual["models"].get(model_id, actual["baseline"])
            for field in ("constant", "coefficients", "intercept"):
                if field in expected:
                    assert found[field] == pytest.approx(expected[field], **tolerance)
            for field in ("rank", "domains", "inputs", "categories", "referenceCategory", "transformedFeatures"):
                assert found.get(field) == expected.get(field)
            for part in ("train", "test", "cvMean", "cvSampleStd"):
                assert found["metrics"][part] == pytest.approx(expected["metrics"][part], **tolerance)
            for score, expected_score in zip(found["metrics"]["folds"], expected["metrics"]["folds"], strict=True):
                assert score == pytest.approx(expected_score, **tolerance)
            for key, value in expected["testResiduals"].items():
                assert found["testResiduals"][key] == pytest.approx(value, **tolerance)


def test_exploratory_notebook_runs_from_clean_kernel(tmp_path, monkeypatch):
    nbformat = pytest.importorskip("nbformat")
    nbclient = pytest.importorskip("nbclient")
    pytest.importorskip("ipykernel")
    root = Path("notebooks/regressao_sintetica.ipynb")
    original = root.read_bytes()
    copied = tmp_path / root.name
    shutil.copyfile(root, copied)
    notebooks = tmp_path / "notebooks"
    notebooks.mkdir()
    shutil.copytree("datasets", tmp_path / "datasets", ignore=shutil.ignore_patterns("exame_diabetes.csv"))
    kernel = tmp_path / "kernel"
    subprocess.run(
        [sys.executable, "-m", "ipykernel", "install", "--prefix", str(kernel), "--name", "regression-lab-test"],
        check=True, capture_output=True, timeout=30,
    )
    monkeypatch.setenv("JUPYTER_PATH", str(kernel / "share" / "jupyter"))
    monkeypatch.setenv("JUPYTER_RUNTIME_DIR", str(tmp_path / "runtime"))
    monkeypatch.setenv("IPYTHONDIR", str(tmp_path / "ipython"))
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "matplotlib"))
    monkeypatch.setenv("MPLBACKEND", "module://matplotlib_inline.backend_inline")
    notebook = nbformat.read(copied, as_version=4)
    assert all(not cell.outputs and cell.execution_count is None for cell in notebook.cells if cell.cell_type == "code")
    started = nbclient.NotebookClient(
        notebook, kernel_name="regression-lab-test", timeout=90,
        resources={"metadata": {"path": str(notebooks)}},
    ).execute()
    assert all(cell.execution_count for cell in started.cells if cell.cell_type == "code")
    assert root.read_bytes() == original
