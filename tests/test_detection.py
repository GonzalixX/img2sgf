"""Test de regresion: compara la deteccion actual con tests/expected.json.

    uv run tests/test_detection.py

Codigo de salida 0 si todas las capturas coinciden, 1 si hay regresiones.
"""

import glob
import json
import os
import sys

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import detector as D  # noqa: E402

from make_expected import board_string, sample_images  # noqa: E402


def diff_boards(exp, got):
    """Lista de (col, fila, esperado, obtenido)."""
    out = []
    for j, (re_, rg) in enumerate(zip(exp.split("\n"), got.split("\n"))):
        for i, (a, b) in enumerate(zip(re_, rg)):
            if a != b:
                out.append((i, j, a, b))
    return out


def main():
    with open(os.path.join(ROOT, "tests", "expected.json"), encoding="utf-8") as fh:
        expected = json.load(fh)

    files = sample_images()
    if not files:
        print("No hay capturas de referencia en tests/muestras/")
        return 1
    fails = 0
    for f in files:
        name = os.path.basename(f)
        exp = expected.get(name)
        if exp is None:
            print(f"[SKIP] {name}: sin referencia")
            continue
        try:
            res = D.analyze(cv2.imread(f))
        except D.DetectionError as e:
            print(f"[FAIL] {name}: excepcion {e}")
            fails += 1
            continue
        if res.get("error"):
            print(f"[FAIL] {name}: {res['error']}")
            fails += 1
            continue

        problems = []
        if list(res["offset"]) != exp["offset"]:
            problems.append(f"offset {res['offset']} != {tuple(exp['offset'])}")
        edges = {k: bool(v["real"]) for k, v in res["edges"].items()}
        if edges != exp["edges"]:
            problems.append(f"bordes {edges} != {exp['edges']}")
        nl = [res["range"][1] - res["range"][0] + 1,
              res["range"][3] - res["range"][2] + 1]
        if nl != exp["n_lines"]:
            problems.append(f"lineas {nl} != {exp['n_lines']}")
        got = board_string(res["stones"], res["size"])
        d = diff_boards(exp["board"], got)
        if d:
            problems.append(f"{len(d)} intersecciones distintas: " +
                            ", ".join(f"({i},{j}) esp={a} obt={b}" for i, j, a, b in d[:8]))
        if res.get("hoshi_conflict"):
            problems.append(f"hoshi fuera de punto estrella: {res['hoshi_conflict']}")

        if problems:
            fails += 1
            print(f"[FAIL] {name}")
            for p in problems:
                print(f"        - {p}")
        else:
            print(f"[ OK ] {name}")

    print(f"\n{len(files) - fails}/{len(files)} capturas correctas")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
