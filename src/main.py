import cv2
import numpy as np
import os
import sys
import subprocess
import glob

# rutas
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAPTURAS_DIR = os.path.join(ROOT_DIR, "capturas")
DEBUG_DIR = os.path.join(ROOT_DIR, "debug")
SGF_DIR = os.path.join(ROOT_DIR, "sgf_output")

# color de madera clara del tablero
WOOD_HSV_LOWER = np.array([10, 90, 120], dtype=np.uint8)
WOOD_HSV_UPPER = np.array([30, 190, 230], dtype=np.uint8)
WOOD_LAB_LOWER = np.array([115, 132, 150], dtype=np.uint8)
WOOD_LAB_UPPER = np.array([175, 150, 175], dtype=np.uint8)

# color de las líneas de la rejilla
TARGET_CORE = np.array([0, 19, 73], dtype=np.uint8)
TARGET_SOFT = np.array([14, 35, 78], dtype=np.uint8)
COLOR_TOL = 28

# morfología de líneas
H_OPEN_KERNEL = (9, 1)
V_OPEN_KERNEL = (1, 9)

# detección de picos
MIN_PEAK_SCORE_RATIO = 0.05
MIN_LINE_SPACING = 40
SMOOTH_KERNEL = 9

# rectificado
RECT_BOARD_SIZE = 900
RECT_MARGIN = 120
RECT_TOTAL = RECT_BOARD_SIZE + 2 * RECT_MARGIN

# análisis de bordes
EDGE_STRIP = 30
EDGE_VALID_FRAC = 0.5

# clasificación
STONE_BLACK_MAX = 95
STONE_WHITE_MIN = 160

# UI bars
UI_TOP_PCT = 0.14
UI_BOTTOM_PCT = 0.12


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def save_debug(name, img):
    cv2.imwrite(os.path.join(DEBUG_DIR, name), img)


def draw_mask_overlay(img, mask, color=(0, 255, 0), alpha=0.35):
    out = img.copy()
    overlay = img.copy()
    overlay[mask > 0] = color
    return cv2.addWeighted(overlay, alpha, out, 1 - alpha, 0)


def largest_connected_component(mask):
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return np.zeros_like(mask), None
    best_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    out = np.zeros_like(mask)
    out[labels == best_label] = 255
    return out, stats[best_label]


def build_board_mask(img):
    """Segmenta el tablero como gran región de madera clara y devuelve hull, máscara y cuadrilátero."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)

    mask_hsv = cv2.inRange(hsv, WOOD_HSV_LOWER, WOOD_HSV_UPPER)
    mask_lab = cv2.inRange(lab, WOOD_LAB_LOWER, WOOD_LAB_UPPER)
    wood_mask = cv2.bitwise_and(mask_hsv, mask_lab)

    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45))
    wood_closed = cv2.morphologyEx(wood_mask, cv2.MORPH_CLOSE, close_kernel, iterations=2)

    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    wood_clean = cv2.morphologyEx(wood_closed, cv2.MORPH_OPEN, open_kernel, iterations=1)

    board_mask, _ = largest_connected_component(wood_clean)

    contours, _ = cv2.findContours(board_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    cnt = max(contours, key=cv2.contourArea)
    hull = cv2.convexHull(cnt)
    hull_mask = np.zeros_like(board_mask)
    cv2.fillConvexPoly(hull_mask, hull, 255)

    return {
        "wood_mask": wood_mask,
        "wood_closed": wood_closed,
        "wood_clean": wood_clean,
        "board_mask": board_mask,
        "hull": hull,
        "hull_mask": hull_mask,
    }


def find_board_quad(img, hull_mask):
    """Usa los píxeles de la rejilla (no el hull de madera) para encontrar el quad.

    La rejilla sólo existe dentro del tablero, no en la UI del app, por lo que
    este método ignora automáticamente el marco de madera de la interfaz.
    Añade un margen hacia fuera para incluir la madera entre la línea exterior
    y el borde físico del tablero.
    """
    m1 = mask_near_color(img, TARGET_CORE, COLOR_TOL)
    m2 = mask_near_color(img, TARGET_SOFT, COLOR_TOL)
    grid = cv2.bitwise_or(m1, m2)
    grid = cv2.bitwise_and(grid, hull_mask)

    # Mantener sólo líneas largas (>= 20 px continuos) para descartar texto UI
    h_long = cv2.morphologyEx(grid, cv2.MORPH_OPEN,
                              cv2.getStructuringElement(cv2.MORPH_RECT, (20, 1)))
    v_long = cv2.morphologyEx(grid, cv2.MORPH_OPEN,
                              cv2.getStructuringElement(cv2.MORPH_RECT, (1, 20)))
    grid = cv2.bitwise_or(h_long, v_long)

    # dilatar para rellenar huecos
    grid = cv2.morphologyEx(grid, cv2.MORPH_DILATE, np.ones((7, 7), np.uint8))

    gys, gxs = np.where(grid > 0)
    if len(gxs) < 200:
        # fallback: usar el hull directamente
        from scipy.spatial import ConvexHull as SH
        pts = hull_mask  # no tenemos hull pts → usar bounding rect
        cnt, _ = cv2.findContours(hull_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnt:
            pts = cnt[0].reshape(-1, 2).astype(np.float32)
        else:
            h, w = img.shape[:2]
            pts = np.array([[0,0],[w-1,0],[w-1,h-1],[0,h-1]], dtype=np.float32)
        s = pts.sum(axis=1); d = pts[:,0] - pts[:,1]
        return np.array([pts[s.argmin()], pts[d.argmax()], pts[s.argmax()], pts[d.argmin()]], dtype=np.float32)

    gpts = np.column_stack([gxs, gys]).astype(np.float32)
    s = gpts.sum(axis=1)
    d = gpts[:, 0] - gpts[:, 1]
    tl = gpts[s.argmin()].copy()
    br = gpts[s.argmax()].copy()
    tr = gpts[d.argmax()].copy()
    bl = gpts[d.argmin()].copy()

    # pad hacia fuera del centro para incluir el margen del tablero
    cx, cy = float(gxs.mean()), float(gys.mean())
    h_img, w_img = img.shape[:2]
    PAD = 35
    for pt in [tl, tr, br, bl]:
        dx = pt[0] - cx
        dy = pt[1] - cy
        n = max(1.0, (dx**2 + dy**2) ** 0.5)
        pt[0] = float(np.clip(pt[0] + PAD * dx / n, 0, w_img - 1))
        pt[1] = float(np.clip(pt[1] + PAD * dy / n, 0, h_img - 1))

    return np.array([tl, tr, br, bl], dtype=np.float32)


def order_quad(pts):
    """Devuelve (TL, TR, BR, BL)."""
    pts = np.array(pts, dtype=np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).flatten()
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(d)]
    bl = pts[np.argmax(d)]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def rectify(img, quad):
    """Warp a vista cenital con margen alrededor del tablero."""
    M = RECT_MARGIN
    S = RECT_BOARD_SIZE
    dst = np.array([
        [M, M],
        [M + S, M],
        [M + S, M + S],
        [M, M + S],
    ], dtype=np.float32)
    H = cv2.getPerspectiveTransform(quad, dst)
    rectified = cv2.warpPerspective(img, H, (RECT_TOTAL, RECT_TOTAL),
                                    flags=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_CONSTANT,
                                    borderValue=(64, 64, 64))
    valid_src = np.full(img.shape[:2], 255, dtype=np.uint8)
    validity = cv2.warpPerspective(valid_src, H, (RECT_TOTAL, RECT_TOTAL),
                                   flags=cv2.INTER_NEAREST,
                                   borderMode=cv2.BORDER_CONSTANT,
                                   borderValue=0)
    return rectified, validity, H


def mask_near_color(img, target_bgr, tol):
    tb, tg, tr = [int(x) for x in target_bgr]
    b, g, r = cv2.split(img)
    return (
        (np.abs(b.astype(np.int16) - tb) <= tol) &
        (np.abs(g.astype(np.int16) - tg) <= tol) &
        (np.abs(r.astype(np.int16) - tr) <= tol)
    ).astype(np.uint8) * 255


def build_grid_mask_rect(rectified):
    """Detecta las líneas de la rejilla en la imagen rectificada."""
    m1 = mask_near_color(rectified, TARGET_CORE, COLOR_TOL)
    m2 = mask_near_color(rectified, TARGET_SOFT, COLOR_TOL)
    line_mask = cv2.bitwise_or(m1, m2)
    line_mask = cv2.morphologyEx(line_mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return line_mask


def smooth_1d(signal, ksize):
    ksize = max(3, int(ksize))
    if ksize % 2 == 0:
        ksize += 1
    kernel = np.ones(ksize, dtype=np.float32) / ksize
    return np.convolve(signal.astype(np.float32), kernel, mode="same")


def find_peaks_1d(signal, min_score_ratio, min_distance):
    if len(signal) == 0:
        return []
    s = smooth_1d(signal, SMOOTH_KERNEL)
    threshold = float(np.max(s)) * float(min_score_ratio)
    candidates = []
    for i in range(1, len(s) - 1):
        if s[i] >= threshold and s[i] >= s[i - 1] and s[i] >= s[i + 1]:
            candidates.append((i, s[i]))
    candidates.sort(key=lambda t: t[1], reverse=True)
    selected = []
    for idx, score in candidates:
        if all(abs(idx - prev) >= min_distance for prev in selected):
            selected.append(idx)
    selected.sort()
    return selected


def projection_debug_image(signal, height=200):
    signal = np.asarray(signal, dtype=np.float32)
    if len(signal) == 0:
        return np.zeros((height, 10, 3), dtype=np.uint8)
    s = signal.copy()
    s -= s.min()
    if s.max() > 0:
        s /= s.max()
    canvas = np.zeros((height, len(s), 3), dtype=np.uint8)
    ys = (height - 1 - s * (height - 1)).astype(np.int32)
    for x in range(1, len(s)):
        cv2.line(canvas, (x - 1, ys[x - 1]), (x, ys[x]), (255, 255, 255), 1)
    return canvas


def detect_grid_in_inner(rectified):
    """Detecta picos de líneas dentro del rectángulo interior del tablero rectificado."""
    M = RECT_MARGIN
    S = RECT_BOARD_SIZE
    inner = rectified[M:M + S, M:M + S]
    grid = build_grid_mask_rect(inner)

    h_mask = cv2.morphologyEx(grid, cv2.MORPH_OPEN,
                              cv2.getStructuringElement(cv2.MORPH_RECT, H_OPEN_KERNEL))
    v_mask = cv2.morphologyEx(grid, cv2.MORPH_OPEN,
                              cv2.getStructuringElement(cv2.MORPH_RECT, V_OPEN_KERNEL))

    score_y = np.sum(h_mask > 0, axis=1).astype(np.float32)
    score_x = np.sum(v_mask > 0, axis=0).astype(np.float32)

    y_peaks_local = find_peaks_1d(score_y, MIN_PEAK_SCORE_RATIO, MIN_LINE_SPACING)
    x_peaks_local = find_peaks_1d(score_x, MIN_PEAK_SCORE_RATIO, MIN_LINE_SPACING)

    # Pasar a coordenadas globales del rectificado
    y_peaks = [p + M for p in y_peaks_local]
    x_peaks = [p + M for p in x_peaks_local]

    return {
        "grid_mask": grid,
        "h_mask": h_mask,
        "v_mask": v_mask,
        "score_y": score_y,
        "score_x": score_x,
        "y_peaks": y_peaks,
        "x_peaks": x_peaks,
    }


def detect_real_edges(img, H_inv, quad, y_peaks, x_peaks):
    """Determina qué lados son bordes reales del tablero.

    Estrategia primaria: muestrea puntos justo FUERA del rect interior en espacio
    rectificado, los transforma de vuelta a la imagen original (H_inv) y comprueba
    si hay color de rejilla.  Sin color → las líneas no continúan → borde real.

    Estrategia de respaldo (cuando valid=0, i.e. el punto cae fuera de la imagen):
    si la esquina del quad está pegada al borde de la imagen, comprueba si esa franja
    de la imagen contiene color de rejilla.  Sin rejilla → madera del marco → borde real.
    """
    img_h, img_w = img.shape[:2]
    m1 = mask_near_color(img, TARGET_CORE, COLOR_TOL)
    m2 = mask_near_color(img, TARGET_SOFT, COLOR_TOL)
    grid_orig = cv2.bitwise_or(m1, m2)

    M = RECT_MARGIN
    S = RECT_BOARD_SIZE
    STRIP = 30
    BOUND_TOL = 20   # px: esquina "pegada al borde" si está a menos de esto
    INNER_STRIP = 45 # px de la imagen a muestrear cuando la esquina está en el borde
    GRID_THRESH = 0.08

    # ── Estrategia primaria: H_inv ──────────────────────────────────────────
    def sample_hinv(pts_rect):
        valid = 0; with_grid = 0
        for rx, ry in pts_rect:
            pt = np.array([[[float(rx), float(ry)]]], dtype=np.float32)
            pt_orig = cv2.perspectiveTransform(pt, H_inv)
            ox = int(round(float(pt_orig[0, 0, 0])))
            oy = int(round(float(pt_orig[0, 0, 1])))
            if 0 <= ox < img_w and 0 <= oy < img_h:
                valid += 1
                if grid_orig[oy, ox] > 0:
                    with_grid += 1
        return valid, with_grid

    top_pts  = [(x, M - STRIP) for x in x_peaks] or [(M + S // 2, M - STRIP)]
    bot_pts  = [(x, M + S + STRIP) for x in x_peaks] or [(M + S // 2, M + S + STRIP)]
    left_pts = [(M - STRIP, y) for y in y_peaks] or [(M - STRIP, M + S // 2)]
    right_pts= [(M + S + STRIP, y) for y in y_peaks] or [(M + S + STRIP, M + S // 2)]

    v_t, g_t = sample_hinv(top_pts)
    v_b, g_b = sample_hinv(bot_pts)
    v_l, g_l = sample_hinv(left_pts)
    v_r, g_r = sample_hinv(right_pts)

    # ── Estrategia de respaldo: franja interior al borde de la imagen ────────
    tl, tr, br, bl = quad[0], quad[1], quad[2], quad[3]

    def _grid_frac(strip):
        if strip.size == 0:
            return None
        ma = mask_near_color(strip, TARGET_CORE, COLOR_TOL)
        mb = mask_near_color(strip, TARGET_SOFT, COLOR_TOL)
        return float((cv2.bitwise_or(ma, mb) > 0).mean())

    def boundary_check(side):
        """True = borde real, False = corte, None = esquina no está en el borde."""
        if side == "top":
            if tl[1] >= BOUND_TOL and tr[1] >= BOUND_TOL:
                return None
            gf = _grid_frac(img[0:INNER_STRIP, :])
        elif side == "bottom":
            if bl[1] <= img_h - BOUND_TOL and br[1] <= img_h - BOUND_TOL:
                return None
            gf = _grid_frac(img[img_h - INNER_STRIP:img_h, :])
        elif side == "left":
            if tl[0] >= BOUND_TOL and bl[0] >= BOUND_TOL:
                return None
            gf = _grid_frac(img[:, 0:INNER_STRIP])
        else:  # right
            if tr[0] <= img_w - BOUND_TOL and br[0] <= img_w - BOUND_TOL:
                return None
            gf = _grid_frac(img[:, img_w - INNER_STRIP:img_w])
        if gf is None:
            return None
        return gf < GRID_THRESH

    # ── Combinar ────────────────────────────────────────────────────────────
    real = {}
    debug = {}
    for side, v, g in [("top", v_t, g_t), ("bottom", v_b, g_b),
                        ("left", v_l, g_l), ("right", v_r, g_r)]:
        if v > 0:
            result = (g / v) < 0.15
            real[side] = result
            debug[side] = f"hinv:{g}/{v}"
        else:
            bc = boundary_check(side)
            if bc is not None:
                real[side] = bc
                debug[side] = f"bnd:{'R' if bc else 'C'}"
            else:
                real[side] = False
                debug[side] = "dflt:F"

    return real, debug


def filter_regular_peaks(peaks):
    """Descarta picos que no encajan en una cuadrícula regular (RANSAC ligero).

    Busca el mayor subconjunto de picos alineados con un paso constante.
    Esto elimina detecciones espurias de UI o zonas de borde.
    """
    if len(peaks) < 3:
        return peaks

    best_inliers = list(range(len(peaks)))

    for i in range(len(peaks)):
        for j in range(i + 1, len(peaks)):
            step = peaks[j] - peaks[i]
            if step < 15:
                continue
            n_steps = j - i
            unit = step / n_steps
            if unit < 15:
                continue
            inliers = []
            for k, p in enumerate(peaks):
                frac = (p - peaks[i]) / unit
                closest = round(frac)
                if abs(p - (peaks[i] + closest * unit)) < 0.35 * unit:
                    inliers.append(k)
            if len(inliers) > len(best_inliers):
                best_inliers = inliers

    return [peaks[k] for k in sorted(set(best_inliers))]


def estimate_step(peaks):
    if len(peaks) < 2:
        return None
    diffs = np.diff(peaks)
    return float(np.median(diffs))


def snap_axis_to_19(peaks, real_low, real_high, step):
    """Asigna a cada pico un índice absoluto 0..18.

    real_low: True si el lado de coordenada baja (top o left) es borde real (índice 0).
    real_high: True si el lado de coordenada alta (bottom o right) es borde real (índice 18).
    """
    if not peaks:
        return None, None
    if real_low and not real_high:
        anchor_idx = 0  # peaks[0] -> abs 0
        abs_indices = list(range(len(peaks)))
    elif real_high and not real_low:
        anchor_idx = 18
        abs_indices = list(range(18 - len(peaks) + 1, 19))
    elif real_low and real_high:
        # ambas anclas: idealmente 19 picos
        anchor_idx = 0
        abs_indices = list(range(len(peaks)))
        if abs_indices[-1] != 18 and len(peaks) <= 19:
            # respetar borde superior y dejar el inferior derivado
            pass
    else:
        return None, None  # caso degenerado
    return abs_indices, anchor_idx


def extrapolate_full_lines(peaks, abs_indices, step):
    """Dado un anclaje de algunos picos a índices 0..18, devuelve para cada índice 0..18
    la posición rectificada estimada. Si está fuera de la zona interior, devuelve None.

    Usa regresión lineal (idx -> pos) sobre los puntos detectados.
    """
    if not peaks or step is None or step <= 0:
        return [None] * 19

    xs = np.array(abs_indices, dtype=np.float64)
    ys = np.array(peaks, dtype=np.float64)
    if len(xs) >= 2:
        # ajuste lineal
        a, b = np.polyfit(xs, ys, 1)
    else:
        a = step
        b = ys[0] - a * xs[0]

    M = RECT_MARGIN
    S = RECT_BOARD_SIZE
    inner_lo = M
    inner_hi = M + S
    out = []
    for idx in range(19):
        pos = a * idx + b
        if inner_lo - 2 <= pos <= inner_hi + 2:
            out.append(pos)
        else:
            out.append(None)
    return out


def classify_intersection(rectified, x, y, radius):
    """Clasifica la intersección. El muestreo se restringe al área interior del
    rectificado para evitar coger píxeles del margen exterior (relleno oscuro)."""
    M = RECT_MARGIN
    S = RECT_BOARD_SIZE
    x = int(round(x))
    y = int(round(y))
    r = int(round(radius))

    # clamp al interior del tablero rectificado
    x1 = max(M, x - r)
    x2 = min(M + S, x + r + 1)
    y1 = max(M, y - r)
    y2 = min(M + S, y + r + 1)

    if x1 >= x2 or y1 >= y2:
        return "."

    patch = rectified[y1:y2, x1:x2]
    if patch.size == 0:
        return "."
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    yy, xx = np.ogrid[:patch.shape[0], :patch.shape[1]]
    cy, cx = (y - y1), (x - x1)
    disk = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
    if not disk.any():
        return "."
    vals = gray[disk]
    mean_v = float(vals.mean())
    if mean_v <= STONE_BLACK_MAX:
        return "B"
    if mean_v >= STONE_WHITE_MIN:
        return "W"
    return "."


def classify_stones_full(rectified, all_y, all_x, step):
    """Recorre las 19x19 intersecciones y devuelve dict {(col, row): 'B'/'W'}.
    Sólo considera intersecciones con coordenadas válidas (dentro del rectificado)."""
    radius = max(6, int(min(s for s in (step,) if s) * 0.4))
    stones = {}
    for row, y in enumerate(all_y):
        if y is None:
            continue
        for col, x in enumerate(all_x):
            if x is None:
                continue
            cls = classify_intersection(rectified, x, y, radius)
            if cls in ("B", "W"):
                stones[(col, row)] = cls
    return stones


def write_sgf(stones, out_path):
    """stones: dict {(col, row): 'B'/'W'} con col, row en 0..18 (col=letra, row=número)."""
    blacks = sorted([(c, r) for (c, r), v in stones.items() if v == "B"])
    whites = sorted([(c, r) for (c, r), v in stones.items() if v == "W"])

    def coord(c, r):
        # SGF: a..s para col y row (0..18)
        return chr(ord("a") + c) + chr(ord("a") + r)

    parts = ["(;FF[4]GM[1]SZ[19]CA[UTF-8]"]
    if blacks:
        parts.append("AB" + "".join(f"[{coord(c, r)}]" for c, r in blacks))
    if whites:
        parts.append("AW" + "".join(f"[{coord(c, r)}]" for c, r in whites))
    parts.append(")")
    sgf = "".join(parts)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(sgf)
    return sgf


def render_19x19(stones, size=760):
    """Render simple del tablero 19x19 para verificación visual."""
    pad = 30
    cell = (size - 2 * pad) // 18
    img = np.full((size, size, 3), (200, 170, 110), dtype=np.uint8)
    for i in range(19):
        x = pad + i * cell
        cv2.line(img, (pad, x), (pad + 18 * cell, x), (40, 40, 40), 1)
        cv2.line(img, (x, pad), (x, pad + 18 * cell), (40, 40, 40), 1)
    for (c, r), v in stones.items():
        cx = pad + c * cell
        cy = pad + r * cell
        color = (0, 0, 0) if v == "B" else (255, 255, 255)
        cv2.circle(img, (cx, cy), int(cell * 0.45), color, -1)
        cv2.circle(img, (cx, cy), int(cell * 0.45), (0, 0, 0), 1)
    return img


def remove_ui_bars(img):
    """Quita barras de UI por color (zonas no-madera adyacentes a top/bottom)."""
    h, w = img.shape[:2]
    top_cut = int(h * UI_TOP_PCT)
    bot_cut = int(h * UI_BOTTOM_PCT)
    out = img.copy()
    return out[top_cut:h - bot_cut, :]


def draw_quad(img, quad, color=(0, 255, 255), thickness=3):
    out = img.copy()
    pts = quad.astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(out, [pts], True, color, thickness)
    for i, p in enumerate(quad):
        cv2.circle(out, tuple(p.astype(int)), 6, (0, 0, 255), -1)
        cv2.putText(out, ["TL", "TR", "BR", "BL"][i],
                    tuple(p.astype(int) + np.array([8, -8])),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    return out


def draw_real_edges(rectified, real_edges):
    out = rectified.copy()
    M = RECT_MARGIN
    S = RECT_BOARD_SIZE
    color_yes = (0, 255, 0)
    color_no = (0, 0, 255)
    sides = {
        "top":    ((M, M), (M + S, M)),
        "bottom": ((M, M + S), (M + S, M + S)),
        "left":   ((M, M), (M, M + S)),
        "right":  ((M + S, M), (M + S, M + S)),
    }
    for side, (p1, p2) in sides.items():
        c = color_yes if real_edges[side] else color_no
        cv2.line(out, p1, p2, c, 6)
    return out


def draw_full_grid(rectified, all_y, all_x, abs_rows, abs_cols):
    out = rectified.copy()
    for row, y in enumerate(all_y):
        if y is None:
            continue
        cv2.line(out, (RECT_MARGIN, int(y)), (RECT_MARGIN + RECT_BOARD_SIZE, int(y)), (0, 200, 0), 1)
    for col, x in enumerate(all_x):
        if x is None:
            continue
        cv2.line(out, (int(x), RECT_MARGIN), (int(x), RECT_MARGIN + RECT_BOARD_SIZE), (200, 0, 0), 1)
    return out


def draw_classified(rectified, all_y, all_x, stones):
    out = rectified.copy()
    for (c, r), v in stones.items():
        x = all_x[c]
        y = all_y[r]
        if x is None or y is None:
            continue
        color = (0, 0, 0) if v == "B" else (255, 255, 255)
        cv2.circle(out, (int(x), int(y)), 14, color, -1)
        cv2.circle(out, (int(x), int(y)), 14, (0, 255, 255), 2)
    return out


def process_image(image_path, debug_subdir=None):
    """Procesa una sola imagen y devuelve (sgf_path, stones, real_edges) o (None, None, None)."""
    name = os.path.splitext(os.path.basename(image_path))[0]
    if debug_subdir is None:
        debug_subdir = name
    debug_dir = os.path.join(DEBUG_DIR, debug_subdir)
    ensure_dir(debug_dir)

    def dbg(filename, img):
        cv2.imwrite(os.path.join(debug_dir, filename), img)

    img = cv2.imread(image_path)
    if img is None:
        print(f"[ERROR] {name}: no se pudo cargar la imagen")
        return None, None, None

    img = remove_ui_bars(img)
    dbg("00_cropped.png", img)

    bm = build_board_mask(img)
    if bm is None:
        print(f"[ERROR] {name}: no se detectó tablero (máscara de madera vacía)")
        return None, None, None

    dbg("01_wood_mask.png", bm["wood_mask"])
    dbg("02_wood_closed.png", bm["wood_closed"])
    dbg("03_wood_clean.png", bm["wood_clean"])
    dbg("04_board_mask.png", bm["board_mask"])
    dbg("05_hull_mask.png", bm["hull_mask"])

    quad = find_board_quad(img, bm["hull_mask"])
    dbg("06_quad.png", draw_quad(img, quad))

    rectified, validity, H = rectify(img, quad)
    H_inv = np.linalg.inv(H)
    dbg("07_rectified.png", rectified)
    dbg("08_validity.png", validity)

    grid = detect_grid_in_inner(rectified)
    dbg("09_grid_mask.png", grid["grid_mask"])
    dbg("10_h_mask.png", grid["h_mask"])
    dbg("11_v_mask.png", grid["v_mask"])
    dbg("12_score_y.png", projection_debug_image(grid["score_y"]))
    dbg("13_score_x.png", projection_debug_image(grid["score_x"]))

    y_peaks = filter_regular_peaks(grid["y_peaks"])
    x_peaks = filter_regular_peaks(grid["x_peaks"])
    print(f"[{name}] picos detectados: {len(y_peaks)} horizontales, {len(x_peaks)} verticales")

    step_y = estimate_step(y_peaks)
    step_x = estimate_step(x_peaks)
    if step_y is None or step_x is None:
        print(f"[ERROR] {name}: no hay picos suficientes para estimar la rejilla")
        return None, None, None

    real_edges, edge_dbg = detect_real_edges(img, H_inv, quad, y_peaks, x_peaks)
    print(f"[{name}] bordes reales: {real_edges} | {edge_dbg}")
    dbg("14_real_edges.png", draw_real_edges(rectified, real_edges))

    abs_rows, _ = snap_axis_to_19(y_peaks, real_edges["top"], real_edges["bottom"], step_y)
    abs_cols, _ = snap_axis_to_19(x_peaks, real_edges["left"], real_edges["right"], step_x)

    if abs_rows is None or abs_cols is None:
        print(f"[ERROR] {name}: ningún borde del tablero es identificable, no se puede ubicar la posición")
        return None, None, None

    print(f"[{name}] filas absolutas: {abs_rows}")
    print(f"[{name}] cols absolutas: {abs_cols}")

    all_y = extrapolate_full_lines(y_peaks, abs_rows, step_y)
    all_x = extrapolate_full_lines(x_peaks, abs_cols, step_x)
    dbg("15_full_grid.png", draw_full_grid(rectified, all_y, all_x, abs_rows, abs_cols))

    stones = classify_stones_full(rectified, all_y, all_x, min(step_y, step_x))
    dbg("16_classified.png", draw_classified(rectified, all_y, all_x, stones))

    board_render = render_19x19(stones)
    dbg("17_board_19x19.png", board_render)

    ensure_dir(SGF_DIR)
    sgf_path = os.path.join(SGF_DIR, f"{name}.sgf")
    write_sgf(stones, sgf_path)
    print(f"[{name}] SGF escrito en {sgf_path} ({len(stones)} piedras)")

    return sgf_path, stones, real_edges


def open_in_katrain(sgf_path):
    try:
        subprocess.Popen(["katrain", sgf_path])
        return True
    except FileNotFoundError:
        try:
            os.startfile(sgf_path)
            return True
        except Exception as e:
            print(f"[WARN] No se pudo abrir el SGF: {e}")
            return False


def main():
    ensure_dir(DEBUG_DIR)
    if len(sys.argv) >= 2:
        targets = sys.argv[1:]
    else:
        targets = sorted(glob.glob(os.path.join(CAPTURAS_DIR, "*.jp*g")) +
                         glob.glob(os.path.join(CAPTURAS_DIR, "*.png")))
    if not targets:
        print("No hay imágenes para procesar.")
        return

    ok_count = 0
    for t in targets:
        print("=" * 70)
        sgf, stones, _ = process_image(t)
        if sgf is not None:
            ok_count += 1
    print("=" * 70)
    print(f"Procesadas correctamente: {ok_count}/{len(targets)}")


if __name__ == "__main__":
    main()
