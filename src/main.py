"""img2sgf - convierte capturas de tsumego (vista parcial del tablero) en SGF.

Uso:
    uv run src/main.py                # procesa todo capturas/
    uv run src/main.py foto.jpeg      # procesa una imagen
    uv run src/main.py --open foto.jpeg
"""

import glob
import os
import subprocess
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import detector as D  # noqa: E402

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAPTURAS_DIR = os.path.join(ROOT_DIR, "capturas")
DEBUG_DIR = os.path.join(ROOT_DIR, "debug")
SGF_DIR = os.path.join(ROOT_DIR, "sgf_output")


# ----------------------------------------------------------------- salida

def write_sgf(stones, out_path, size=19):
    def coord(c, r):
        return chr(ord("a") + c) + chr(ord("a") + r)

    blacks = sorted([k for k, v in stones.items() if v == "B"])
    whites = sorted([k for k, v in stones.items() if v == "W"])
    parts = [f"(;FF[4]GM[1]SZ[size]CA[UTF-8]".replace("size", str(size))]
    if blacks:
        parts.append("AB" + "".join(f"[{coord(c, r)}]" for c, r in blacks))
    if whites:
        parts.append("AW" + "".join(f"[{coord(c, r)}]" for c, r in whites))
    parts.append("PL[B])")
    sgf = "".join(parts)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(sgf)
    return sgf


def board_ascii(stones, size=19):
    rows = []
    header = "   " + " ".join(chr(ord("A") + i if i < 8 else ord("A") + i + 1)
                              for i in range(size))
    rows.append(header)
    for j in range(size):
        line = f"{size - j:2d} "
        for i in range(size):
            v = stones.get((i, j))
            line += ("." if v is None else v) + " "
        rows.append(line.rstrip())
    return "\n".join(rows)


def render_board(stones, hoshi_detected=(), size=19, cell=34, pad=26):
    n = pad * 2 + cell * (size - 1)
    img = np.full((n, n, 3), (150, 190, 225), np.uint8)
    for i in range(size):
        p = pad + i * cell
        cv2.line(img, (pad, p), (pad + cell * (size - 1), p), (60, 60, 60), 1)
        cv2.line(img, (p, pad), (p, pad + cell * (size - 1)), (60, 60, 60), 1)
    for i in (3, 9, 15):
        for j in (3, 9, 15):
            cv2.circle(img, (pad + i * cell, pad + j * cell), 3, (60, 60, 60), -1)
    for (i, j) in hoshi_detected:
        cv2.circle(img, (pad + i * cell, pad + j * cell), 7, (0, 180, 255), 2)
    for (i, j), v in stones.items():
        c = (20, 20, 20) if v == "B" else (250, 250, 250)
        cv2.circle(img, (pad + i * cell, pad + j * cell), int(cell * 0.46), c, -1)
        cv2.circle(img, (pad + i * cell, pad + j * cell), int(cell * 0.46), (0, 0, 0), 1)
    return img


def overlay_original(img, res):
    """Dibuja la rejilla absoluta detectada y las piedras sobre la foto."""
    out = img.copy()
    model = res["model"]
    i0, i1, j0, j1 = res["range"]
    off_i, off_j = res.get("offset", (None, None))
    size = res.get("size", 19)
    edges = res["edges"]

    def line(a, b, color, th=2):
        pa = model.to_img([a])[0]
        pb = model.to_img([b])[0]
        cv2.line(out, tuple(np.int32(pa)), tuple(np.int32(pb)), color, th, cv2.LINE_AA)

    for i in range(i0, i1 + 1):
        real = (i == i0 and edges["left"]["real"]) or (i == i1 and edges["right"]["real"])
        line([i, j0], [i, j1], (0, 255, 0) if real else (255, 200, 0),
             4 if real else 1)
    for j in range(j0, j1 + 1):
        real = (j == j0 and edges["top"]["real"]) or (j == j1 and edges["bottom"]["real"])
        line([i0, j], [i1, j], (0, 255, 0) if real else (255, 200, 0),
             4 if real else 1)

    for (i, j), v in res.get("stones_rel", {}).items():
        p = np.int32(model.to_img([[i, j]])[0])
        cv2.circle(out, tuple(p), 16, (0, 0, 0) if v == "B" else (255, 255, 255), -1)
        cv2.circle(out, tuple(p), 16, (0, 0, 255), 2)
    for (i, j) in res.get("hoshi_rel", []):
        p = np.int32(model.to_img([[i, j]])[0])
        cv2.circle(out, tuple(p), 10, (0, 200, 255), 2)

    if off_i is not None and off_j is not None:
        for i in range(i0, i1 + 1):
            p = np.int32(model.to_img([[i, j0]])[0])
            cv2.putText(out, str(i + off_i), (p[0] - 8, p[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
        for j in range(j0, j1 + 1):
            p = np.int32(model.to_img([[i0, j]])[0])
            cv2.putText(out, str(j + off_j), (p[0] + 6, p[1] + 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
    return out


# ---------------------------------------------------------------- proceso

def process_image(path, debug=True, verbose=True):
    name = os.path.splitext(os.path.basename(path))[0]
    ddir = os.path.join(DEBUG_DIR, name)
    if debug:
        os.makedirs(ddir, exist_ok=True)

    def dbg(fn, im):
        if debug:
            cv2.imwrite(os.path.join(ddir, fn), im)

    img = cv2.imread(path)
    if img is None:
        print(f"[ERROR] {name}: no se pudo leer la imagen")
        return None

    try:
        res = D.analyze(img, dbg=dbg if debug else None)
    except D.DetectionError as e:
        print(f"[ERROR] {name}: {e}")
        return None

    i0, i1, j0, j1 = res["range"]
    ed = res["edges"]
    if verbose:
        print(f"[{name}] rejilla {i1-i0+1}x{j1-j0+1} lineas  "
              f"resid={res['lattice_residual']:.3f}  tam={res['size']}")
        print("          bordes: " + "  ".join(
            f"{k}={'SI' if v['real'] else 'no'}({v['reason']})" for k, v in ed.items()))
        print(f"          offset={res['offset']} via {res['offset_src']}  "
              f"hoshi={res['hoshi_rel']}")

    if debug:
        dbg("06_overlay.png", overlay_original(img, res))

    if res.get("error"):
        print(f"[ERROR] {name}: {res['error']}")
        return None

    stones = res["stones"]
    if debug:
        dbg("07_board.png", render_board(stones, res["hoshi"], res["size"]))

    os.makedirs(SGF_DIR, exist_ok=True)
    sgf_path = os.path.join(SGF_DIR, f"{name}.sgf")
    write_sgf(stones, sgf_path, res["size"])
    nb = sum(1 for v in stones.values() if v == "B")
    nw = len(stones) - nb
    if verbose:
        print(f"          piedras: {nb}N {nw}B -> {sgf_path}")
    return {"name": name, "res": res, "sgf": sgf_path, "stones": stones}


def open_in_katrain(sgf_path):
    try:
        subprocess.Popen(["katrain", sgf_path])
        return True
    except FileNotFoundError:
        try:
            os.startfile(sgf_path)  # noqa: S606
            return True
        except Exception as e:
            print(f"[WARN] no se pudo abrir el SGF: {e}")
            return False


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    flags = {a for a in sys.argv[1:] if a.startswith("--")}
    targets = args or sorted(glob.glob(os.path.join(CAPTURAS_DIR, "*.jp*g")) +
                             glob.glob(os.path.join(CAPTURAS_DIR, "*.png")))
    if not targets:
        print("No hay imagenes para procesar.")
        return
    ok = 0
    for t in targets:
        print("=" * 72)
        r = process_image(t)
        if r:
            ok += 1
            if "--open" in flags:
                open_in_katrain(r["sgf"])
    print("=" * 72)
    print(f"Procesadas: {ok}/{len(targets)}")


if __name__ == "__main__":
    main()
