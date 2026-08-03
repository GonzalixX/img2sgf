"""Genera tests/expected.json a partir de la salida actual del detector.

OJO: solo debe ejecutarse cuando la salida ha sido verificada VISUALMENTE
(vista cenital rectificada con la clasificacion superpuesta).  El fichero
resultante es la referencia de regresion.
"""

import glob
import json
import os
import sys

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import detector as D  # noqa: E402


def board_string(stones, size=19):
    return "\n".join(
        "".join(stones.get((i, j), ".") for i in range(size)) for j in range(size))


def sample_images():
    """Capturas de referencia: la bandeja de entrada y las ya procesadas."""
    out = []
    for d in ("capturas", os.path.join("capturas", "procesado")):
        for ext in ("*.jp*g", "*.png"):
            out += glob.glob(os.path.join(ROOT, d, ext))
    return sorted(out, key=os.path.basename)


def main():
    files = sample_images()
    data = {}
    for f in files:
        name = os.path.basename(f)
        res = D.analyze(cv2.imread(f))
        data[name] = {
            "offset": list(res["offset"]),
            "size": res["size"],
            "edges": {k: bool(v["real"]) for k, v in res["edges"].items()},
            "n_lines": [res["range"][1] - res["range"][0] + 1,
                        res["range"][3] - res["range"][2] + 1],
            "board": board_string(res["stones"], res["size"]),
        }
        print(f"{name}: {len(res['stones'])} piedras")
    out = os.path.join(ROOT, "tests", "expected.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=1, ensure_ascii=False)
    print("escrito", out)


if __name__ == "__main__":
    main()
