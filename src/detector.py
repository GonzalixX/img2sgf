"""Motor de reconocimiento de tableros de Go (vista parcial, perspectiva).

Idea central
------------
La imagen es una proyeccion perspectiva de un plano (el tablero).  Por tanto las
dos familias de lineas de la cuadricula convergen cada una en un punto de fuga.
Con los dos puntos de fuga se construye una homografia que rectifica el tablero
a una vista cenital donde la cuadricula es un reticulo cuadrado uniforme.
Sobre esa vista es trivial:
  * medir el paso y localizar cada linea,
  * decidir que bordes visibles son bordes REALES del tablero,
  * situar la vista parcial dentro del 19x19 absoluto,
  * clasificar las piedras.

El modulo no depende de recortes fijos de UI ni de umbrales de color del quad.
"""

from __future__ import annotations

import math
import cv2
import numpy as np

# ---------------------------------------------------------------- constantes

# Medidas sobre las capturas de este juego (siempre la misma paleta):
#   madera del tablero : H~17  S~140-190  V~165-200
#   barra UI inferior  : H~17  S~196-205  V~120-130
#   estera / hojas     : H~11-24  S>190  V<110
#   piedra negra       : S~0    V~25-45      piedra blanca: S<40 V>200
# Los umbrales de V se expresan RELATIVOS al tono medido de la madera en cada
# captura (v_ref) y los tamanos en pixeles relativos a la resolucion, para
# tolerar reescalados y variaciones de brillo.
WOOD_H = (11, 26)
WOOD_V_REL = 0.79            # madera si V >= 0.79 * v_ref
STONE_WHITE_S_MAX = 70
STONE_WHITE_V_REL = 0.92     # blanca si V >= 0.92 * v_ref
STONE_BLACK_V_REL = 0.56     # negra si V <= 0.56 * v_ref ...
STONE_BLACK_VMIN_REL = 0.02  # ... pero no negro puro (relleno del rectificado)
STONE_BLACK_S_MAX = 95

REF_LONG_SIDE = 1600.0       # resolucion de referencia de las capturas

# rectificado canonico
CELL = 60           # px por interseccion en la vista canonica
BOARD_MARGIN = 1.6  # celdas de margen alrededor del tablero completo

# deteccion de lineas
MIN_SEG_LEN = 55    # px a resolucion de referencia
ANGLE_TOL = 30.0    # grados respecto a la orientacion dominante de la familia

DEFAULT_SIZE = 19


class Params:
    """Parametros adaptados a una captura concreta (escala y tono de madera)."""

    def __init__(self, img):
        h, w = img.shape[:2]
        self.scale = max(h, w) / REF_LONG_SIDE
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        woody = ((H >= WOOD_H[0] - 3) & (H <= WOOD_H[1] + 4) &
                 (S >= 80) & (S <= 235) & (V >= 50))
        if woody.sum() > 5000:
            # percentil alto: el goban es la madera MAS CLARA de la pantalla
            self.v_ref = float(np.percentile(V[woody], 70))
            self.s_ref = float(np.median(S[woody]))
        else:
            self.v_ref, self.s_ref = 180.0, 165.0
        self.wood_v_min = WOOD_V_REL * self.v_ref
        self.wood_s = (max(55.0, self.s_ref - 80), min(238.0, self.s_ref + 40))
        self.white_v_min = STONE_WHITE_V_REL * self.v_ref
        self.black_v_max = STONE_BLACK_V_REL * self.v_ref
        self.black_v_min = STONE_BLACK_VMIN_REL * self.v_ref

    def k(self, base):
        """Tamano de kernel (impar) escalado a la resolucion de la captura."""
        v = int(round(base * self.scale))
        v = max(3, v)
        return v + 1 if v % 2 == 0 else v

    def px(self, base):
        return max(1, int(round(base * self.scale)))


# ------------------------------------------------------------------ utiles

def _hsv(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2HSV)


def fill_holes(mask, max_area=None):
    """Rellena agujeros interiores de una mascara binaria.

    Con `max_area` solo se rellenan los huecos menores que ese area (evita
    tragarse la barra de UI, que queda "encerrada" entre el tablero y el borde
    de la imagen).
    """
    h, w = mask.shape
    ff = mask.copy()
    tmp = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(ff, tmp, (0, 0), 255)
    holes = cv2.bitwise_not(ff)
    if max_area is None:
        return cv2.bitwise_or(mask, holes)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(holes, 8)
    keep = np.zeros_like(mask)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] <= max_area:
            keep[lab == i] = 255
    return cv2.bitwise_or(mask, keep)


def erode(mask, k):
    """Erosion que SI recorta en el borde de la imagen (borderValue=0)."""
    return cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0)


def largest_component(mask):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n <= 1:
        return mask
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (lab == best).astype(np.uint8) * 255


def stone_color_masks(img, P):
    """Mascaras de piedra negra y blanca en la imagen original."""
    hsv = _hsv(img)
    H, S, V = cv2.split(hsv)
    black = ((V <= P.black_v_max) & (V >= P.black_v_min) &
             (S <= STONE_BLACK_S_MAX)).astype(np.uint8) * 255
    white = ((V >= P.white_v_min) & (S <= STONE_WHITE_S_MAX)).astype(np.uint8) * 255
    return black, white


def wood_mask(img, P):
    """Pixeles de madera del goban (sin morfologia)."""
    hsv = _hsv(img)
    H, S, V = cv2.split(hsv)
    return ((H >= WOOD_H[0]) & (H <= WOOD_H[1]) &
            (S >= P.wood_s[0]) & (S <= P.wood_s[1]) &
            (V >= P.wood_v_min)).astype(np.uint8) * 255


def _stone_blobs(img, P):
    sb, sw = stone_color_masks(img, P)
    kd = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (P.k(15), P.k(15)))
    return cv2.morphologyEx(cv2.bitwise_or(sb, sw), cv2.MORPH_OPEN, kd)


def surface_mask(img, P):
    """Superficie continua del goban, sin invadir la UI.

    Cierre PEQUENO (suficiente para puentear las lineas de la cuadricula, ~6px,
    pero no la juntura oscura que separa el tablero de la barra de UI, ~16px) y
    componente conexa mayor.
    """
    m = cv2.bitwise_or(wood_mask(img, P), _stone_blobs(img, P))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE,
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (P.k(9), P.k(9))))
    m = largest_component(m)
    return fill_holes(m, max_area=0.01 * img.shape[0] * img.shape[1])


def board_region(img, P):
    """Mascara de la superficie de madera del tablero (componente mayor).

    Las piedras se rellenan como parte del tablero; las barras de UI y el fondo
    quedan fuera por color (V mas bajo y S mas alta que la madera del goban).
    """
    m = cv2.bitwise_or(wood_mask(img, P), _stone_blobs(img, P))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE,
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (P.k(25), P.k(25))))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN,
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (P.k(21), P.k(21))))
    m = largest_component(m)
    # huecos pequenos (sombras, texto) si; la barra de UI no
    m = fill_holes(m, max_area=0.02 * img.shape[0] * img.shape[1])
    return m


def line_response(img, P, stones_dilated=None):
    """Mascara de estructuras oscuras finas (lineas de la cuadricula).

    Si se pasa `stones_dilated`, se eliminan los bordes oscuros de las piedras,
    que de otro modo simulan continuaciones de linea junto al borde del tablero.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (P.k(15), P.k(15)))
    bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k)
    _, m = cv2.threshold(bh, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if stones_dilated is not None:
        m = cv2.bitwise_and(m, cv2.bitwise_not(stones_dilated))
    return m


# --------------------------------------------------------- puntos de fuga

def _seg_line(x1, y1, x2, y2):
    p1 = np.array([x1, y1, 1.0])
    p2 = np.array([x2, y2, 1.0])
    l = np.cross(p1, p2)
    n = math.hypot(l[0], l[1])
    return l / n if n > 1e-9 else l


def detect_segments(mask, P):
    segs = cv2.HoughLinesP(mask, 1, np.pi / 720, threshold=P.px(55),
                           minLineLength=P.px(MIN_SEG_LEN), maxLineGap=P.px(8))
    if segs is None:
        return np.zeros((0, 4), np.float32)
    return segs[:, 0, :].astype(np.float32)


def split_families(segs):
    """Divide los segmentos en familia casi-horizontal y casi-vertical."""
    if len(segs) == 0:
        return segs, segs
    ang = np.degrees(np.arctan2(segs[:, 3] - segs[:, 1],
                                segs[:, 2] - segs[:, 0])) % 180.0
    # distancia angular a 0 (horizontal) y a 90 (vertical)
    dh = np.minimum(ang, 180.0 - ang)
    dv = np.abs(ang - 90.0)
    fam_h = segs[dh <= dv]
    fam_v = segs[dv < dh]
    # descartar los muy oblicuos respecto a su familia
    if len(fam_h):
        a = np.degrees(np.arctan2(fam_h[:, 3] - fam_h[:, 1],
                                  fam_h[:, 2] - fam_h[:, 0])) % 180.0
        a = np.minimum(a, 180.0 - a)
        fam_h = fam_h[a <= ANGLE_TOL]
    if len(fam_v):
        a = np.abs(np.degrees(np.arctan2(fam_v[:, 3] - fam_v[:, 1],
                                         fam_v[:, 2] - fam_v[:, 0])) % 180.0 - 90.0)
        fam_v = fam_v[a <= ANGLE_TOL]
    return fam_h, fam_v


def _lengths(segs):
    return np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])


def _vp_inliers(vp, segs, tol_deg=0.8):
    """Segmentos cuya direccion apunta al vp (error angular < tol)."""
    mx = (segs[:, 0] + segs[:, 2]) * 0.5
    my = (segs[:, 1] + segs[:, 3]) * 0.5
    if abs(vp[2]) < 1e-9:
        dx = np.full_like(mx, vp[0])
        dy = np.full_like(my, vp[1])
    else:
        dx = vp[0] / vp[2] - mx
        dy = vp[1] / vp[2] - my
    sx = segs[:, 2] - segs[:, 0]
    sy = segs[:, 3] - segs[:, 1]
    cross = np.abs(dx * sy - dy * sx)
    dot = np.abs(dx * sx + dy * sy)
    ang = np.degrees(np.arctan2(cross, np.maximum(dot, 1e-9)))
    ang = np.minimum(ang, 180.0 - ang)
    return ang <= tol_deg


def fit_vp(segs, iters=400, tol_deg=0.8, rng=None):
    """RANSAC ponderado por longitud para el punto de fuga de una familia."""
    if len(segs) < 2:
        return None, np.zeros(len(segs), bool)
    rng = rng or np.random.default_rng(12345)
    lines = np.array([_seg_line(*s) for s in segs])
    w = _lengths(segs)
    p = w / w.sum()
    best_score, best_vp, best_in = -1.0, None, None
    n = len(segs)
    for _ in range(iters):
        i, j = rng.choice(n, 2, replace=False, p=p)
        vp = np.cross(lines[i], lines[j])
        if abs(vp[0]) + abs(vp[1]) + abs(vp[2]) < 1e-9:
            continue
        inl = _vp_inliers(vp, segs, tol_deg)
        score = float(w[inl].sum())
        if score > best_score:
            best_score, best_vp, best_in = score, vp, inl
    if best_vp is None:
        return None, np.zeros(n, bool)
    # refinado por minimos cuadrados (error algebraico ponderado)
    for _ in range(3):
        L = lines[best_in] * w[best_in, None]
        if len(L) < 2:
            break
        _, _, Vt = np.linalg.svd(L)
        vp = Vt[-1]
        inl = _vp_inliers(vp, segs, tol_deg)
        if inl.sum() < 2:
            break
        best_vp, best_in = vp, inl
    return best_vp, best_in


# --------------------------------------------------------- rectificacion

def rect_from_vps(vp1, vp2, region_mask, target=1500):
    """Homografia imagen -> plano donde las dos familias son ejes ortogonales.

    Devuelve R (3x3) y el tamano del lienzo (w, h).
    """
    l = np.cross(vp1, vp2)
    if abs(l[2]) < 1e-12:
        Haff = np.eye(3)
    else:
        l = l / l[2]
        Haff = np.array([[1.0, 0, 0], [0, 1.0, 0], [l[0], l[1], l[2]]])

    d1 = Haff @ vp1
    d2 = Haff @ vp2
    d1 = d1[:2] / (np.linalg.norm(d1[:2]) + 1e-12)
    d2 = d2[:2] / (np.linalg.norm(d2[:2]) + 1e-12)
    M = np.array([[d1[0], d2[0]], [d1[1], d2[1]]])
    if abs(np.linalg.det(M)) < 1e-9:
        return None, None
    A2 = np.linalg.inv(M)
    A = np.eye(3)
    A[:2, :2] = A2
    R = A @ Haff

    ys, xs = np.where(region_mask > 0)
    if len(xs) == 0:
        return None, None
    pts = np.column_stack([xs, ys]).astype(np.float32).reshape(-1, 1, 2)
    # submuestrear para velocidad
    if len(pts) > 20000:
        idx = np.linspace(0, len(pts) - 1, 20000).astype(int)
        pts = pts[idx]
    tp = cv2.perspectiveTransform(pts, R).reshape(-1, 2)
    if not np.all(np.isfinite(tp)):
        return None, None
    lo = tp.min(axis=0)
    hi = tp.max(axis=0)
    span = np.maximum(hi - lo, 1e-6)
    scale = float(target / span.max())
    S = np.array([[scale, 0, -lo[0] * scale + 10],
                  [0, scale, -lo[1] * scale + 10],
                  [0, 0, 1.0]])
    R = S @ R
    w = int(span[0] * scale) + 20
    h = int(span[1] * scale) + 20
    return R, (w, h)


# ------------------------------------------------------------- reticulo 1D

def _peaks(profile, min_dist):
    prof = cv2.GaussianBlur(profile.reshape(-1, 1).astype(np.float32),
                            (1, 5), 0).ravel()
    if prof.max() <= 0:
        return np.zeros((0,), int), prof
    thr = prof.max() * 0.12
    cand = [(i, prof[i]) for i in range(1, len(prof) - 1)
            if prof[i] >= thr and prof[i] >= prof[i - 1] and prof[i] >= prof[i + 1]]
    cand.sort(key=lambda t: -t[1])
    sel = []
    for i, _ in cand:
        if all(abs(i - j) >= min_dist for j in sel):
            sel.append(i)
    return np.array(sorted(sel)), prof


def fit_lattice_1d(peaks, weights, span):
    """Ajusta (paso, fase) a un conjunto de picos con posibles huecos/espurios.

    Devuelve (step, phase, indices, inlier_mask) donde pos ~ phase + idx*step.
    """
    peaks = np.asarray(peaks, float)
    if len(peaks) < 3:
        return None
    diffs = np.diff(peaks)
    base = float(np.median(diffs))
    # el paso real puede ser un divisor si faltan lineas: probar el minimo comun
    cands = []
    for c in (np.percentile(diffs, 25), base, np.min(diffs)):
        if c > 8:
            cands.append(float(c))
    best = None
    for c in cands:
        for step in np.linspace(c * 0.85, c * 1.15, 61):
            if step < 10:
                continue
            # fase optima por mediana de residuos
            idx = np.round((peaks - peaks[0]) / step)
            phase = float(np.median(peaks - idx * step))
            res = np.abs(peaks - (phase + idx * step))
            inl = res < 0.11 * step
            score = float(weights[inl].sum()) - 0.001 * res[inl].sum()
            if best is None or score > best[0]:
                best = (score, step, phase, idx, inl)
    if best is None:
        return None
    _, step, phase, idx, inl = best
    # refinado por minimos cuadrados sobre inliers
    if inl.sum() >= 2:
        A = np.column_stack([idx[inl], np.ones(int(inl.sum()))])
        sol, *_ = np.linalg.lstsq(A, peaks[inl], rcond=None)
        step, phase = float(sol[0]), float(sol[1])
        idx = np.round((peaks - phase) / step)
        res = np.abs(peaks - (phase + idx * step))
        inl = res < 0.18 * step
    idx = idx - idx[inl].min()
    return step, phase, idx.astype(int), inl


# ------------------------------------------------------------------ modelo

class BoardModel:
    """Homografia reticulo->imagen y utilidades de muestreo."""

    def __init__(self, H):
        self.H = H              # (i,j,1) -> imagen
        self.Hinv = np.linalg.inv(H)

    def to_img(self, ij):
        pts = np.asarray(ij, np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.H).reshape(-1, 2)

    def to_lattice(self, xy):
        pts = np.asarray(xy, np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.Hinv).reshape(-1, 2)


def fit_homography_lattice(xs, ys, xidx, yidx, R):
    """Correspondencias (i,j) -> imagen a partir de picos en el espacio rect0."""
    Rinv = np.linalg.inv(R)
    src, dst = [], []
    for xi, x in zip(xidx, xs):
        for yj, y in zip(yidx, ys):
            src.append([xi, yj])
            dst.append([x, y])
    src = np.array(src, np.float32)
    dst = np.array(dst, np.float32).reshape(-1, 1, 2)
    dst_img = cv2.perspectiveTransform(dst, Rinv).reshape(-1, 2)
    H, _ = cv2.findHomography(src, dst_img, 0)
    return H


def normalize_axes(H, center_ij):
    """Asegura que +i va hacia la derecha y +j hacia abajo en la imagen.

    Devuelve (H_norm, K) donde K es la matriz entera tal que
    H_norm = H @ K  (es decir, ij_viejo = K @ ij_nuevo).
    """
    m = BoardModel(H)
    c = m.to_img([center_ij])[0]
    di = m.to_img([[center_ij[0] + 1, center_ij[1]]])[0] - c
    dj = m.to_img([[center_ij[0], center_ij[1] + 1]])[0] - c
    K = np.eye(3)
    if abs(di[0]) < abs(di[1]):
        K = K @ np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]], float)
        di, dj = dj, di
    F = np.eye(3)
    if di[0] < 0:
        F[0, 0] = -1
    if dj[1] < 0:
        F[1, 1] = -1
    K = K @ F
    return H @ K, K


# ------------------------------------------------- lineas / bordes reales

def cell_size_at(model, ij):
    """Tamano aproximado de celda (px en la imagen) alrededor de (i,j)."""
    p = model.to_img([ij, [ij[0] + 1, ij[1]], [ij[0], ij[1] + 1]])
    a = float(np.linalg.norm(p[1] - p[0]))
    b = float(np.linalg.norm(p[2] - p[0]))
    return max(4.0, (a + b) * 0.5)


def board_wood_stats(img, region, P):
    """Mediana de S y V de la madera del tablero (referencia por imagen)."""
    hsv = _hsv(img)
    sel = (region > 0) & (wood_mask(img, P) > 0)
    if sel.sum() < 500:
        sel = region > 0
    return float(np.median(hsv[..., 1][sel])), float(np.median(hsv[..., 2][sel]))


def _sample_wood(img, pts, rad, s_ref, v_ref, dv=32, ds=38):
    """True donde el parche local es madera del MISMO tono que el tablero.

    Distingue el goban (V alto) de la barra de UI (misma tonalidad pero mas
    oscura y saturada), que es lo que confunde a una simple mascara de color.
    """
    hsv = _hsv(img)
    h, w = hsv.shape[:2]
    out = np.zeros(len(pts), bool)
    r = max(2, int(round(rad)))
    for k, (x, y) in enumerate(pts):
        xi, yi = int(round(x)), int(round(y))
        if xi - r < 0 or yi - r < 0 or xi + r >= w or yi + r >= h:
            continue
        patch = hsv[yi - r:yi + r + 1, xi - r:xi + r + 1]
        s = float(np.median(patch[..., 1]))
        v = float(np.median(patch[..., 2]))
        out[k] = (v >= v_ref - dv) and (s <= s_ref + ds)
    return out


def _sample_mask(mask, pts, rad):
    """Para cada punto, 1 si hay pixel activo en un entorno de radio rad."""
    h, w = mask.shape
    out = np.zeros(len(pts), np.float32)
    valid = np.zeros(len(pts), bool)
    r = max(1, int(round(rad)))
    for k, (x, y) in enumerate(pts):
        xi, yi = int(round(x)), int(round(y))
        if xi < 0 or yi < 0 or xi >= w or yi >= h:
            continue
        valid[k] = True
        x1, x2 = max(0, xi - r), min(w, xi + r + 1)
        y1, y2 = max(0, yi - r), min(h, yi + r + 1)
        out[k] = 1.0 if mask[y1:y2, x1:x2].max() > 0 else 0.0
    return out, valid


def line_evidence(model, line_mask, region, stones, axis, k, other_range,
                  n_samples=60):
    """Fraccion de muestras con pixel de linea a lo largo de la linea `k`.

    axis=0: linea vertical i=k (recorre j).  axis=1: linea horizontal j=k.
    Solo cuentan las muestras visibles: dentro de la imagen, sobre el tablero y
    fuera de las piedras (que tapan la linea).
    """
    lo, hi = other_range
    ts = np.linspace(lo, hi, n_samples)
    if axis == 0:
        ij = [[k, t] for t in ts]
    else:
        ij = [[t, k] for t in ts]
    pts = model.to_img(ij)
    cs = cell_size_at(model, [k, (lo + hi) / 2] if axis == 0 else [(lo + hi) / 2, k])
    hit, valid = _sample_mask(line_mask, pts, max(2.0, cs * 0.06))
    inreg, _ = _sample_mask(region, pts, 1)
    onstone, _ = _sample_mask(stones, pts, 1)
    use = valid & (inreg > 0) & (onstone == 0)
    cov = float(use.sum()) / len(ts)
    if use.sum() < 6:
        return 0.0, cov
    return float(hit[use].mean()), cov


def existing_lines(model, line_mask, region, stones, axis, idx_range, other_range,
                   thr=0.55, min_cov=0.25, max_extend=4):
    """Recorta lineas fantasma y extiende a lineas reales no detectadas."""
    lo, hi = idx_range

    def ok(k):
        ev, cov = line_evidence(model, line_mask, region, stones, axis, k, other_range)
        return cov >= min_cov and ev >= thr

    # recortar extremos sin evidencia
    while hi > lo and not ok(lo):
        lo += 1
    while hi > lo and not ok(hi):
        hi -= 1
    # extender mientras siga habiendo linea
    for _ in range(max_extend):
        if ok(lo - 1):
            lo -= 1
        else:
            break
    for _ in range(max_extend):
        if ok(hi + 1):
            hi += 1
        else:
            break
    return lo, hi


STRIP_OFFSETS = (0.18, 0.30, 0.42, 0.54)
EDGE_THICK_RATIO = 2.5   # el borde del goban se dibuja mucho mas grueso


def line_thickness(view, P, axis, k, other_range, stones_mask=None, inward=0):
    """Grosor mediano (en px de la vista cenital) de la linea `k`.

    En este juego la linea del BORDE del tablero se dibuja mucho mas gruesa que
    las interiores; sirve para reconocer el borde aunque no se vea el margen de
    madera que hay detras.
    """
    gray = cv2.cvtColor(view.img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    cell = view.cell
    half = int(cell * 0.40)
    lo, hi = other_range
    ws = []
    t = lo + 0.5
    while t <= hi - 0.4:                      # entre intersecciones
        if axis == 0:
            x, y = view.px(k, 0)[0], view.px(0, t)[1]
            prof = gray[max(0, y - 2):y + 3, x - half:x + half + 1]
            okmask = view.valid[max(0, y - 2):y + 3, x - half:x + half + 1]
            stone = None if stones_mask is None else stones_mask[max(0, y - 2):y + 3,
                                                                 x - half:x + half + 1]
        else:
            x, y = view.px(t, 0)[0], view.px(0, k)[1]
            prof = gray[y - half:y + half + 1, max(0, x - 2):x + 3].T
            okmask = view.valid[y - half:y + half + 1, max(0, x - 2):x + 3].T
            stone = None if stones_mask is None else stones_mask[y - half:y + half + 1,
                                                                 max(0, x - 2):x + 3].T
        t += 1.0
        if prof.size < 10 or okmask.min() == 0:
            continue
        if stone is not None and stone.max() > 0:
            continue
        line = prof.mean(axis=0)
        c = len(line) // 2
        if inward:
            # solo el lado interior: sirve cuando el margen exterior esta
            # cortado por el encuadre
            line = line[c:] if inward > 0 else line[:c + 1][::-1]
            c = 0
        base = float(np.percentile(line, 80))
        dark = line < base - 0.14 * P.v_ref
        if not dark[max(0, c - 2):c + 3].any():
            continue                      # la linea no cae donde se espera
        if dark[-2:].any() or (not inward and dark[:2].any()):
            continue                      # la mancha no esta acotada por madera
        # longitud del tramo oscuro que contiene el centro
        a = b = c
        while a > 0 and dark[a - 1]:
            a -= 1
        while b < len(dark) - 1 and dark[b + 1]:
            b += 1
        while not dark[a] and a < b:      # centro exacto podia estar claro
            a += 1
        ws.append(b - a + 1)
    if len(ws) < 2:
        return None
    return float(np.median(ws))


def thick_edge_test(view, P, axis, k, other_range, inner_range, stones_mask=None,
                    outward=0):
    """True si la linea `k` es notablemente mas gruesa que las interiores.

    Se exige medir el grosor COMPLETO (mancha oscura acotada por madera a ambos
    lados): medir solo la mitad interior daba falsos positivos, y un borde
    inventado coloca mal todo el problema.
    """
    for inward in (0,):
        w_edge = line_thickness(view, P, axis, k, other_range, stones_mask, inward)
        if w_edge is None:
            continue
        inner = []
        for m in range(inner_range[0], inner_range[1] + 1):
            if m == k:
                continue
            w = line_thickness(view, P, axis, m, other_range, stones_mask, inward)
            if w:
                inner.append(w)
        if len(inner) < 2:
            continue
        ref = float(np.median(inner))
        return (w_edge >= EDGE_THICK_RATIO * ref), (w_edge, ref)
    return None, None


def edge_test(model, line_mask, img, wood_ref, axis, k, outward, other_range):
    """Comprueba si la linea `k` es el borde real del tablero.

    Recorre la franja de tablero que hay justo por fuera y comprueba, para cada
    linea PERPENDICULAR, si esta continua en toda la franja:
      - continua  -> el tablero sigue -> la imagen esta cortada ahi
      - no sigue (solo madera lisa) -> es el borde real del goban
    Si la franja no es madera visible del tablero (fuera de imagen o tapada por
    la UI) no se puede afirmar que sea borde: se considera corte.
    """
    lo, hi = other_range
    idxs = list(range(int(math.ceil(lo)), int(math.floor(hi)) + 1))
    if len(idxs) < 2:
        return {"real": False, "reason": "sin-transversales"}
    cs = cell_size_at(model, [k, (lo + hi) / 2] if axis == 0 else [(lo + hi) / 2, k])
    rad = max(2.0, cs * 0.07)

    n_cont = n_used = 0
    n_ctrl = 0
    for t in idxs:
        pts_on, pts_off = [], []
        for d in STRIP_OFFSETS:
            o = d * outward
            if axis == 0:
                pts_on.append([k + o, t])
                pts_off.append([k + o, t + 0.5])
            else:
                pts_on.append([t, k + o])
                pts_off.append([t + 0.5, k + o])
        pon = model.to_img(pts_on)
        hon, von = _sample_mask(line_mask, pon, rad)
        ron = _sample_wood(img, pon, max(3.0, cs * 0.10), *wood_ref)
        ok = von & ron
        # hay que ver tablero al menos hasta ~1/3 de celda hacia fuera: si solo
        # se ve el primer punto, la franja esta tapada (UI) o fuera de imagen
        if ok.sum() < 2 or not ok[0] or not ok[1]:
            continue
        n_used += 1
        if hon[ok].mean() >= 0.75:
            n_cont += 1
        pof = model.to_img(pts_off)
        hof, vof = _sample_mask(line_mask, pof, rad)
        ok2 = vof & ok
        if ok2.sum() >= 2 and hof[ok2].mean() >= 0.75:
            n_ctrl += 1

    cov = n_used / len(idxs)
    if cov < 0.4 or n_used < 2:
        return {"real": None, "cov": cov, "cont": 0.0,
                "reason": f"franja no visible (cov={cov:.2f})"}
    frac = n_cont / n_used
    ctrl = n_ctrl / n_used
    cont = frac >= 0.45 and frac > ctrl + 0.25
    return {"real": not cont, "cov": cov, "cont": frac, "ctrl": ctrl,
            "reason": f"cont={frac:.2f} ctrl={ctrl:.2f} cov={cov:.2f}"}


def decide_edge(model, lraw, img, wood_ref, view, P, axis, k, outward,
                other_range, inner_range, stones_mask=None):
    """Combina los dos criterios de borde real.

    1. Franja exterior: si las lineas perpendiculares continuan, la imagen esta
       cortada; si solo hay madera lisa, es el borde del goban.
    2. Grosor de la linea: el borde del goban es mucho mas grueso.  Sirve cuando
       la franja no es visible (encuadre justo o UI encima).
    """
    r = edge_test(model, lraw, img, wood_ref, axis, k, outward, other_range)
    if r["real"] is not None:
        return r
    thick, info = thick_edge_test(view, P, axis, k, other_range, inner_range,
                                  stones_mask, outward)
    if thick is None:
        r["real"] = False
        r["reason"] += " | grosor no medible"
        return r
    r["real"] = bool(thick)
    r["reason"] += f" | grosor {info[0]:.1f} vs {info[1]:.1f}"
    return r


# ------------------------------------------------------- vista canonica

class RectView:
    """Vista cenital de la zona visible, indexada por coordenadas del reticulo."""

    def __init__(self, img, region, model, i0, i1, j0, j1, cell=CELL, margin=1.3):
        self.i0, self.i1, self.j0, self.j1 = i0, i1, j0, j1
        self.cell = cell
        self.margin = margin
        w = int(round((i1 - i0 + 2 * margin) * cell))
        h = int(round((j1 - j0 + 2 * margin) * cell))
        S = np.array([[cell, 0, (margin - i0) * cell],
                      [0, cell, (margin - j0) * cell],
                      [0, 0, 1.0]])
        W = S @ np.linalg.inv(model.H)
        self.S, self.W = S, W
        self.img = cv2.warpPerspective(img, W, (w, h), flags=cv2.INTER_LINEAR,
                                       borderMode=cv2.BORDER_CONSTANT,
                                       borderValue=(0, 0, 0))
        ones = np.full(img.shape[:2], 255, np.uint8)
        self.valid = cv2.warpPerspective(ones, W, (w, h), flags=cv2.INTER_NEAREST,
                                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        self.region = cv2.warpPerspective(region, W, (w, h), flags=cv2.INTER_NEAREST,
                                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    def px(self, i, j):
        return (int(round((i - self.i0 + self.margin) * self.cell)),
                int(round((j - self.j0 + self.margin) * self.cell)))

    def inside(self, i, j):
        x, y = self.px(i, j)
        return 0 <= x < self.img.shape[1] and 0 <= y < self.img.shape[0]


def stone_masks(view, P, cell=CELL):
    """Mascaras de piedra en la vista cenital, limitadas a pixeles reales.

    Fuera del area valida el warp rellena de negro, que se confundiria con
    piedras negras: por eso se recorta con la validez y la region.
    """
    canon = view.img if isinstance(view, RectView) else view
    hsv = _hsv(canon)
    H, S, V = cv2.split(hsv)
    white = ((S <= STONE_WHITE_S_MAX) & (V >= P.white_v_min)).astype(np.uint8) * 255
    black = ((V <= P.black_v_max) & (V >= P.black_v_min) &
             (S <= STONE_BLACK_S_MAX + 40)).astype(np.uint8) * 255
    if isinstance(view, RectView):
        usable = cv2.bitwise_and(erode(view.valid, 5), view.region)
        white = cv2.bitwise_and(white, usable)
        black = cv2.bitwise_and(black, usable)
    r = max(3, int(cell * 0.30))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r))
    white = cv2.morphologyEx(white, cv2.MORPH_OPEN, k)
    black = cv2.morphologyEx(black, cv2.MORPH_OPEN, k)
    if isinstance(view, RectView):
        black = drop_ui_blobs(black, V, cell, P)
    return black, white


def drop_ui_blobs(mask, V, cell, P):
    """Elimina manchas negras que no son piedras (notch del movil, barras UI).

    Medido en estas capturas: una piedra negra ocupa ~0.4 celda^2 y su V mediana
    es ~0.16*v_ref (gris muy oscuro, nunca negro puro).  El notch es negro
    absoluto y cubre mas de una celda entera.
    """
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n <= 1:
        return mask
    out = mask.copy()
    for c in range(1, n):
        comp = lab == c
        area = stats[c, cv2.CC_STAT_AREA] / (cell * cell)
        vmed = float(np.median(V[comp]))
        if vmed < 0.03 * P.v_ref or (vmed < 0.12 * P.v_ref and area > 0.7):
            out[comp] = 0
    return out


def classify_stones(view, black, white):
    """Clasifica cada interseccion visible del reticulo (coords relativas).

    Las fracciones se normalizan por el area REALMENTE visible del disco, para
    no perder piedras cortadas por el borde de la imagen ni inventarlas donde
    solo hay relleno.
    """
    stones = {}
    seen = set()
    cell = view.cell
    r = max(2, int(cell * 0.16))
    usable = cv2.bitwise_and(erode(view.valid, 5), view.region)
    for j in range(view.j0 - 1, view.j1 + 2):
        for i in range(view.i0 - 1, view.i1 + 2):
            if not view.inside(i, j):
                continue
            x, y = view.px(i, j)
            if view.valid[y, x] == 0 or view.region[y, x] == 0:
                continue
            sl = (slice(max(0, y - r), y + r + 1), slice(max(0, x - r), x + r + 1))
            nu = float((usable[sl] > 0).sum())
            if nu < 0.25 * (2 * r + 1) ** 2:
                continue          # apenas hay pixeles reales: no clasificable
            seen.add((i, j))
            nb = float((black[sl] > 0).sum()) / nu
            nw = float((white[sl] > 0).sum()) / nu
            # ademas de dominar el disco, la piedra debe cubrir la interseccion
            if nb > 0.5 and nb >= nw and black[y, x] > 0:
                stones[(i, j)] = "B"
            elif nw > 0.5 and white[y, x] > 0:
                stones[(i, j)] = "W"
    return stones, seen


def detect_hoshi(view, stones, P):
    """Detecta puntos estrella (hoshi) en intersecciones vacias (coords rel).

    El hoshi es un disco pequeno, oscuro y REDONDO centrado en la interseccion.
    Se exige forma (area y circularidad) para no confundirlo con vetas oscuras
    de la madera ni con sombras de las piedras.
    """
    gray = cv2.cvtColor(view.img, cv2.COLOR_BGR2GRAY)
    hsv = _hsv(view.img)
    wood_sel = ((view.region > 0) & (hsv[..., 2] > 0.65 * P.v_ref) &
                (hsv[..., 1] > 90))
    if wood_sel.sum() < 200:
        return []
    s_ref = float(np.median(hsv[..., 1][wood_sel]))
    v_ref = float(np.median(hsv[..., 2][wood_sel]))
    cell = view.cell
    r_dot = cell * 0.115                      # radio tipico del hoshi
    # oscuro respecto al entorno local
    bg = cv2.medianBlur(gray, int(cell * 0.5) | 1)
    dark = ((bg.astype(np.int16) - gray.astype(np.int16)) >
            0.17 * P.v_ref).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                  (max(3, int(r_dot)), max(3, int(r_dot))))
    dots = cv2.morphologyEx(dark, cv2.MORPH_OPEN, k)   # elimina lineas finas
    n, lab, stats, cent = cv2.connectedComponentsWithStats(dots, 8)
    area_lo = 0.35 * math.pi * r_dot ** 2
    area_hi = 3.2 * math.pi * r_dot ** 2
    found = []
    for c in range(1, n):
        a = stats[c, cv2.CC_STAT_AREA]
        if not (area_lo <= a <= area_hi):
            continue
        w_, h_ = stats[c, cv2.CC_STAT_WIDTH], stats[c, cv2.CC_STAT_HEIGHT]
        if max(w_, h_) > 3.2 * r_dot or min(w_, h_) < 0.9 * r_dot:
            continue
        if abs(w_ - h_) > 0.9 * r_dot:                 # debe ser redondo
            continue
        cx, cy = cent[c]
        i = round((cx / cell) - view.margin + view.i0)
        j = round((cy / cell) - view.margin + view.j0)
        if (i, j) in stones:
            continue
        px, py = view.px(i, j)
        if math.hypot(px - cx, py - cy) > 0.22 * cell:  # centrado en la cruz
            continue
        if not (view.i0 <= i <= view.i1 and view.j0 <= j <= view.j1):
            continue
        if view.valid[int(cy), int(cx)] == 0 or view.region[int(cy), int(cx)] == 0:
            continue
        # el entorno inmediato debe ser madera del tablero (descarta UI: globos,
        # texto, iconos que caen por casualidad sobre una interseccion)
        rr = int(cell * 0.42)
        y1, y2 = max(0, py - rr), min(view.img.shape[0], py + rr + 1)
        x1, x2 = max(0, px - rr), min(view.img.shape[1], px + rr + 1)
        sub = hsv[y1:y2, x1:x2]
        if sub.size == 0:
            continue
        if not (float(np.median(sub[..., 2])) >= v_ref - 32 and
                float(np.median(sub[..., 1])) <= s_ref + 38 and
                WOOD_H[0] <= float(np.median(sub[..., 0])) <= WOOD_H[1]):
            continue
        # el hoshi es marron oscuro (mismo tinte que las lineas), no negro:
        # descarta contornos negros de iconos de la UI
        dot = hsv[lab == c]
        if (float(np.median(dot[:, 1])) < 100
                or float(np.median(dot[:, 2])) > 0.78 * P.v_ref
                or not (4 <= float(np.median(dot[:, 0])) <= 30)):
            continue
        found.append((i, j))
    return sorted(set(found))


# ------------------------------------------------- posicion absoluta 19x19

STAR = (3, 9, 15)


def _axis_candidates(lo, hi, real_lo, real_hi, size):
    """Offsets posibles para un eje y de donde vienen."""
    if real_lo and real_hi:
        n = hi - lo + 1
        if n == size:
            return [-lo], "ambos-bordes"
        # incoherente: no caben dos bordes reales con esas lineas
        return [-lo, size - 1 - hi], f"bordes-incoherentes(n={n}!={size})"
    if real_lo:
        return [-lo], "borde-bajo"
    if real_hi:
        return [size - 1 - hi], "borde-alto"
    return [off for off in range(-lo, size - hi)], "libre"


def resolve_offsets(i_range, j_range, edges, hoshi, size=DEFAULT_SIZE):
    """Situa la vista parcial en el tablero absoluto.

    Prioridad: bordes reales del goban.  Si falta anclaje en algun eje, se
    votan los offsets con los hoshi detectados (un hoshi verdadero cae en
    (3|9|15, 3|9|15)); se exige un ganador unico.
    """
    i0, i1 = i_range
    j0, j1 = j_range
    ci, si = _axis_candidates(i0, i1, edges["left"]["real"], edges["right"]["real"], size)
    cj, sj = _axis_candidates(j0, j1, edges["top"]["real"], edges["bottom"]["real"], size)

    if len(ci) == 1 and len(cj) == 1:
        return ci[0], cj[0], si, sj

    best, best_score, ties = None, -1, 0
    for oi in ci:
        for oj in cj:
            score = sum(1 for (hi_, hj) in hoshi
                        if (hi_ + oi) in STAR and (hj + oj) in STAR)
            if score > best_score:
                best, best_score, ties = (oi, oj), score, 1
            elif score == best_score:
                ties += 1
    if best is not None and best_score >= 1 and ties == 1:
        return best[0], best[1], (si + "+hoshi"), (sj + "+hoshi")
    oi = ci[0] if len(ci) == 1 else None
    oj = cj[0] if len(cj) == 1 else None
    return oi, oj, si, sj


# ------------------------------------------------------------- orquestador

class DetectionError(Exception):
    pass


def analyze(img, size=DEFAULT_SIZE, dbg=None):
    """Analiza una imagen y devuelve el diccionario de resultados.

    dbg: callable(nombre, imagen) opcional para volcar pasos intermedios.
    """
    def dump(name, im):
        if dbg is not None:
            dbg(name, im)

    out = {}
    P = Params(img)
    out["params"] = P
    region = board_region(img, P)
    kd = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (P.k(9), P.k(9)))
    stones_big = cv2.dilate(_stone_blobs(img, P), kd, iterations=2)
    lraw = line_response(img, P, stones_big)
    region_er = erode(region, P.k(13))
    lmask = cv2.bitwise_and(lraw, region_er)
    dump("01_region.png", cv2.merge([region, stones_big, region]))
    dump("02_lines.png", lmask)

    segs = detect_segments(lmask, P)
    fh, fv = split_families(segs)
    if len(fh) < 2 or len(fv) < 2:
        raise DetectionError(f"pocos segmentos (H={len(fh)}, V={len(fv)})")
    vph, inh = fit_vp(fh)
    vpv, inv_ = fit_vp(fv)
    if vph is None or vpv is None:
        raise DetectionError("no se pudieron estimar los puntos de fuga")
    out["vp"] = (vph, vpv)
    out["n_segments"] = (len(fh), len(fv))

    R, canvas = rect_from_vps(vph, vpv, region, target=1100)
    if R is None:
        raise DetectionError("rectificacion degenerada")

    wl = cv2.warpPerspective(lmask, R, canvas, flags=cv2.INTER_NEAREST)
    wr = cv2.warpPerspective(region_er, R, canvas, flags=cv2.INTER_NEAREST)
    wv = cv2.warpPerspective(np.full(img.shape[:2], 255, np.uint8), R, canvas,
                             flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
                             borderValue=0)
    wl = cv2.bitwise_and(wl, cv2.bitwise_and(wr, erode(wv, P.k(11))))
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (41, 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 41))
    h_only = cv2.morphologyEx(wl, cv2.MORPH_OPEN, hk)
    v_only = cv2.morphologyEx(wl, cv2.MORPH_OPEN, vk)
    dump("03_rect_lines.png", cv2.merge([wl, h_only, v_only]))

    prof_y = (h_only > 0).sum(axis=1).astype(np.float32)
    prof_x = (v_only > 0).sum(axis=0).astype(np.float32)
    py, prof_y_s = _peaks(prof_y, 25)
    px_, prof_x_s = _peaks(prof_x, 25)
    if len(py) < 3 or len(px_) < 3:
        raise DetectionError(f"pocas lineas detectadas ({len(px_)}x{len(py)})")

    laty = fit_lattice_1d(py, prof_y_s[py], canvas[1])
    latx = fit_lattice_1d(px_, prof_x_s[px_], canvas[0])
    if laty is None or latx is None:
        raise DetectionError("no se pudo ajustar el reticulo")
    stepy, phy, idy, iny = laty
    stepx, phx, idx_, inx = latx
    out["rect_step"] = (stepx, stepy)
    out["n_lines_raw"] = (int(inx.sum()), int(iny.sum()))

    H_L = fit_homography_lattice(px_[inx], py[iny], idx_[inx], idy[iny], R)
    if H_L is None:
        raise DetectionError("homografia del reticulo fallida")
    ci = (idx_[inx].min() + idx_[inx].max()) / 2
    cj = (idy[iny].min() + idy[iny].max()) / 2
    H_L, K = normalize_axes(H_L, [ci, cj])
    model = BoardModel(H_L)

    # indices reales tras la normalizacion, re-basados a 0
    cross = []
    Rinv = np.linalg.inv(R)
    for x in px_[inx]:
        for y in py[iny]:
            cross.append([x, y])
    cross_img = cv2.perspectiveTransform(
        np.array(cross, np.float32).reshape(-1, 1, 2), Rinv).reshape(-1, 2)
    lat = model.to_lattice(cross_img)
    imin, imax = int(round(lat[:, 0].min())), int(round(lat[:, 0].max()))
    jmin, jmax = int(round(lat[:, 1].min())), int(round(lat[:, 1].max()))
    T = np.array([[1, 0, imin], [0, 1, jmin], [0, 0, 1]], float)
    model = BoardModel(H_L @ T)
    i0, i1 = 0, imax - imin
    j0, j1 = 0, jmax - jmin
    resid = float(np.abs(lat - np.round(lat)).max())
    out["lattice_residual"] = resid

    # recortar/extender hasta el conjunto real de lineas visibles
    for _ in range(2):
        i0, i1 = existing_lines(model, lraw, region, stones_big, 0,
                                (i0, i1), (j0, j1))
        j0, j1 = existing_lines(model, lraw, region, stones_big, 1,
                                (j0, j1), (i0, i1))
    if i0 != 0 or j0 != 0:
        T = np.array([[1, 0, i0], [0, 1, j0], [0, 0, 1]], float)
        model = BoardModel(model.H @ T)
        i1, j1 = i1 - i0, j1 - j0
        i0 = j0 = 0
    out["model"] = model
    out["range"] = (i0, i1, j0, j1)

    # vista rectificada
    view = RectView(img, region, model, i0, i1, j0, j1)
    black, white = stone_masks(view, P, view.cell)
    dump("04_rectview.png", view.img)
    dump("05_stones.png", cv2.merge([black, np.zeros_like(black), white]))
    stones_view = cv2.dilate(cv2.bitwise_or(black, white),
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))

    # bordes reales (la visibilidad de la franja se juzga contra el tono de la
    # madera del propio tablero, para no confundir el goban con la barra de UI)
    wood_ref = board_wood_stats(img, region_er, P)
    out["wood_ref"] = wood_ref
    edges = {
        "left":   decide_edge(model, lraw, img, wood_ref, view, P, 0, i0, -1,
                              (j0, j1), (i0, i1), stones_view),
        "right":  decide_edge(model, lraw, img, wood_ref, view, P, 0, i1, +1,
                              (j0, j1), (i0, i1), stones_view),
        "top":    decide_edge(model, lraw, img, wood_ref, view, P, 1, j0, -1,
                              (i0, i1), (j0, j1), stones_view),
        "bottom": decide_edge(model, lraw, img, wood_ref, view, P, 1, j1, +1,
                              (i0, i1), (j0, j1), stones_view),
    }
    out["edges"] = edges

    stones_rel, seen = classify_stones(view, black, white)
    hoshi = detect_hoshi(view, stones_rel, P)
    out["view"] = view
    out["stones_rel"] = stones_rel
    out["hoshi_rel"] = hoshi

    out["size"] = size

    off_i, off_j, src_i, src_j = resolve_offsets((i0, i1), (j0, j1), edges,
                                                 hoshi, size)
    out["offset"] = (off_i, off_j)
    out["offset_src"] = (src_i, src_j)
    # aviso: hoshi detectado que no cae en punto estrella con esta colocacion
    if off_i is not None and off_j is not None:
        bad = [(i + off_i, j + off_j) for i, j in hoshi
               if (i + off_i) not in STAR or (j + off_j) not in STAR]
        out["hoshi_conflict"] = bad
    if off_i is None or off_j is None:
        out["error"] = f"no se puede situar en el tablero (cols: {src_i}, filas: {src_j})"
        out["stones"] = {}
        out["hoshi"] = []
        return out

    stones = {}
    for (i, j), v in stones_rel.items():
        a, b = i + off_i, j + off_j
        if 0 <= a < size and 0 <= b < size:
            stones[(a, b)] = v
    out["stones"] = stones
    out["hoshi"] = [(i + off_i, j + off_j) for i, j in hoshi]
    return out
