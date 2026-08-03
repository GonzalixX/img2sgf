"""Robustez: la misma captura con variaciones realistas debe dar el MISMO tablero.

Variaciones probadas: reescalado (otras resoluciones de movil / recompresion de
WhatsApp), calidad JPEG, brillo y contraste.

    uv run tests/test_robustness.py
"""

import glob
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import detector as D  # noqa: E402

from make_expected import board_string, sample_images  # noqa: E402


def jpeg(img, q):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def brightness(img, alpha, beta):
    return cv2.convertScaleAbs(img, alpha=alpha, beta=beta)


def crop(im, top=0.0, bottom=0.0, left=0.0, right=0.0):
    h, w = im.shape[:2]
    return im[int(h * top):h - int(h * bottom), int(w * left):w - int(w * right)]


# Recortes: cambian el encuadre pero conservan la esquina del tablero, asi que
# la posicion absoluta debe salir igual y las piedras vistas no pueden
# contradecir la referencia (pueden faltar las que quedan fuera de plano).
CROPS = [
    ("recorte sup 8%", lambda im: crop(im, top=0.08)),
    ("recorte inf 8%", lambda im: crop(im, bottom=0.08)),
    ("recorte izq 6%", lambda im: crop(im, left=0.06)),
    ("recorte der 6%", lambda im: crop(im, right=0.06)),
    ("recorte 4 lados", lambda im: crop(im, 0.04, 0.04, 0.03, 0.03)),
]

VARIANTS = [
    ("escala 0.60", lambda im: cv2.resize(im, None, fx=0.60, fy=0.60, interpolation=cv2.INTER_AREA)),
    ("escala 0.80", lambda im: cv2.resize(im, None, fx=0.80, fy=0.80, interpolation=cv2.INTER_AREA)),
    ("escala 1.47", lambda im: cv2.resize(im, None, fx=1.47, fy=1.47, interpolation=cv2.INTER_CUBIC)),
    ("jpeg q40", lambda im: jpeg(im, 40)),
    ("jpeg q25", lambda im: jpeg(im, 25)),
    ("brillo +18", lambda im: brightness(im, 1.0, 18)),
    ("brillo -18", lambda im: brightness(im, 1.0, -18)),
    ("contraste 1.15", lambda im: brightness(im, 1.15, -10)),
    ("contraste 0.88", lambda im: brightness(im, 0.88, 8)),
]


def main():
    with open(os.path.join(ROOT, "tests", "expected.json"), encoding="utf-8") as fh:
        expected = json.load(fh)
    files = sample_images()
    only = sys.argv[1:] or None

    total = fails = abstained = 0
    per_variant = {}
    for f in files:
        name = os.path.basename(f)
        exp = expected.get(name)
        if exp is None:
            continue
        img = cv2.imread(f)
        for vname, fn in VARIANTS:
            if only and vname not in only:
                continue
            total += 1
            per_variant.setdefault(vname, [0, 0, 0])
            per_variant[vname][1] += 1
            try:
                res = D.analyze(fn(img))
                err = res.get("error")
            except D.DetectionError as e:
                res, err = None, str(e)
            if err:
                fails += 1
                per_variant[vname][0] += 1
                print(f"[FAIL] {name} | {vname}: {err}")
                continue
            got = board_string(res["stones"], res["size"])
            if list(res["offset"]) != exp["offset"]:
                fails += 1
                per_variant[vname][0] += 1
                print(f"[FAIL] {name} | {vname}: offset {res['offset']} != {tuple(exp['offset'])}")
            elif got != exp["board"]:
                d = [(i, j, a, b) for j, (ra, rb) in
                     enumerate(zip(exp["board"].split("\n"), got.split("\n")))
                     for i, (a, b) in enumerate(zip(ra, rb)) if a != b]
                fails += 1
                per_variant[vname][0] += 1
                print(f"[FAIL] {name} | {vname}: {len(d)} dif -> {d[:6]}")

    # --- recortes: la posicion debe mantenerse y no puede haber contradicciones
    for f in files:
        name = os.path.basename(f)
        exp = expected.get(name)
        if exp is None:
            continue
        img = cv2.imread(f)
        exp_rows = exp["board"].split("\n")
        for vname, fn in CROPS:
            if only and vname not in only:
                continue
            total += 1
            per_variant.setdefault(vname, [0, 0, 0])
            per_variant[vname][1] += 1
            try:
                res = D.analyze(fn(img))
                err = res.get("error")
            except D.DetectionError as e:
                res, err = None, str(e)
            if err:
                # recortar puede borrar la prueba de donde esta el borde; que el
                # programa lo diga es correcto (nunca debe inventar la posicion)
                abstained += 1
                per_variant[vname][2] += 1
                print(f"[ABST] {name} | {vname}: {err}")
                continue
            # el offset puede cambiar (se ve una linea menos), pero las
            # coordenadas ABSOLUTAS de las piedras vistas no pueden cambiar
            bad = [f"({i},{j}) esp={exp_rows[j][i]} obt={v}"
                   for (i, j), v in res["stones"].items()
                   if exp_rows[j][i] != v]
            if bad:
                fails += 1
                per_variant[vname][0] += 1
                print(f"[FAIL] {name} | {vname}: {'; '.join(bad[:5])}")

    print()
    for v, (bad, n, abst) in per_variant.items():
        extra = f"   ({abst} sin anclaje)" if abst else ""
        print(f"  {v:16s} {n - bad - abst}/{n}{extra}")
    print(f"\n{total - fails - abstained}/{total} variantes correctas | "
          f"{abstained} abstenciones (avisan de que no pueden anclar) | "
          f"{fails} ERRORES")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
