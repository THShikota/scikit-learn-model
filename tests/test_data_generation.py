import math
from pathlib import Path

import pytest

from regression_lab.data import features_and_target, parse_dataset
from regression_lab.generation import GENERATION_SEED, generate_csv, random_streams, target_values
from regression_lab.schema import FEATURES, SCENARIOS

HEADER = "id_registro,genero,idade,peso,altura,alvo_sintetico\n"
ROW = "1,F,20,80.2,165.5,-2.5\n"


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_generated_data_reproduces_repository_bytes(scenario):
    generated = generate_csv(scenario, GENERATION_SEED)
    assert generated == generate_csv(scenario, GENERATION_SEED)
    assert generated != generate_csv(scenario, 43)
    assert generated == (Path("datasets") / SCENARIOS[scenario]).read_bytes()
    frame = parse_dataset(generated)
    assert len(frame) == 1000
    assert frame["id_registro"].tolist() == list(range(1, 1001))
    assert frame["idade"].between(18, 82).all()
    assert frame["peso"].between(44, 132).all()
    assert frame["altura"].between(140, 205).all()
    assert set(frame["genero"]) == {"F", "M"}
    assert frame["alvo_sintetico"].map(math.isfinite).all()
    assert frame["id_registro"].is_unique and not frame.duplicated(subset=list(FEATURES)).any()
    assert not frame.isna().any().any()


def test_rng_spawns_separate_streams_and_scenarios():
    first_attributes, first_target = random_streams(42, "sem-sinal")
    first_attributes.integers(0, 50, 4000)
    second_attributes, second_target = random_streams(42, "sem-sinal")
    assert first_target.random(10).tolist() == second_target.random(10).tolist()
    other_attributes, other_target = random_streams(42, "com-sinal")
    assert second_attributes.random(10).tolist() != other_attributes.random(10).tolist()
    assert second_target.random(10).tolist() != other_target.random(10).tolist()


def test_targets_follow_independence_and_documented_formula():
    original = [(1, "F", 30, 80.0, 160.0), (2, "M", 45, 90.0, 180.0)]
    altered = [(99, "M", 70, 50.0, 205.0), (12, "F", 18, 54.0, 145.0)]
    for rows in (original, altered):
        _, noise = random_streams(42, "sem-sinal")
        _, expected = random_streams(42, "sem-sinal")
        assert target_values("sem-sinal", rows, noise) == expected.normal(30, 14, 2).tolist()
    _, noise = random_streams(42, "com-sinal")
    _, expected = random_streams(42, "com-sinal")
    expected_offsets = [30 - 9 - 2.24 + 1.44 + 1.7 * (31.25 - 28), 30 - 2.25 + 0.56 - 0.96 + 1.7 * (90 / 3.24 - 28) + 4]
    assert target_values("com-sinal", original, noise) == pytest.approx(expected.normal(0, 8, 2) + expected_offsets)
    _, noise = random_streams(42, "com-sinal")
    _, expected = random_streams(42, "com-sinal")
    assert target_values("com-sinal", original, noise) == target_values(
        "com-sinal", [(999, *row[1:]) for row in original], expected
    )


@pytest.mark.parametrize(("content", "message"), [
    ("", "Cabeçalho"),
    (HEADER, "sem registros"),
    (HEADER.replace("peso", "idade") + ROW, "Cabeçalho"),
    (HEADER.replace("peso", "extra") + ROW, "Cabeçalho"),
    (HEADER + "1,F,20,55.5,160\n", "campos"),
    (HEADER + "1,F,20,,160,2\n", "vazio"),
    (HEADER + "0,F,20,55,160,2\n", "intervalo inteiro"),
    (HEADER + "1,F,20.2,55,160,2\n", "inteiros"),
    (HEADER + "1,X,20,55,160,2\n", "Categoria"),
    (HEADER + "1,F,20,NaN,160,2\n", "reais"),
    (HEADER + "1,F,20,55,160,Infinity\n", "reais"),
    (HEADER + "1,F,20,1e400,160,2\n", "finitos"),
    (HEADER + "1,F,20,55,0,2\n", "positivos"),
    (HEADER + ROW + "1,M,21,81,170,3\n", "id_registro repetido"),
    (HEADER + ROW + "2,F,20,80.2,165.5,3\n", "Atributos repetidos"),
])
def test_invalid_dataset(content, message):
    with pytest.raises(ValueError, match=message):
        parse_dataset(content.encode())


def test_csv_accepts_bom_and_named_order_and_excludes_id_and_target():
    frame = parse_dataset(
        "alvo_sintetico,altura,peso,idade,genero,id_registro\r\n2,160,70.5,20,M,1\r\n".encode("utf-8-sig")
    )
    features, target = features_and_target(frame)
    assert tuple(features) == FEATURES and target.tolist() == [2.0]
    with pytest.raises(ValueError, match="UTF-8"):
        parse_dataset(b"\xff")
