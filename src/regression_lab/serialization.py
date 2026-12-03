"""Strict JSON and atomic output for reproducible local artifacts."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def write_bytes(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(content)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_json(path: Path, value: object) -> None:
    text = json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True)
    write_bytes(path, (text + "\n").encode("utf-8"))


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Chave JSON repetida")
        result[key] = value
    return result


def _invalid_constant(value: str) -> None:
    raise ValueError(f"Constante JSON inválida: {value}")


def read_json(text: str) -> object:
    return json.loads(text, parse_constant=_invalid_constant, object_pairs_hook=_unique_object)
