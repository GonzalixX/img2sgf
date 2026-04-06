import cv2
import numpy as np
import os
import math

IMAGE_PATH = r"capturas\WhatsApp Image 2026-04-05 at 18.44.01.jpeg"
DEBUG_DIR = r"C:\Users\gonza\Documents\Proyectos\go\img2sgf\debug"

CROP_TOP = 200
CROP_BOTTOM = 200   # ajusta si quieres quitar la barra inferior de la app

# Color objetivo de la cuadrícula: 
TARGET_BGR = np.array([0, 19, 73], dtype=np.uint8)   # #491300
JPEG_TOL = 20
MAX_GRAY = 100

# Hough
HOUGH_THRESHOLD = 12
MIN_LINE_LENGTH = 18
MAX_LINE_GAP = 10

# Clasificación angular
ANGLE_TOL_DEG = 20

# Merge
RHO_TOL = 14
THETA_TOL_DEG = 6
ENDPOINT_GAP = 50

# Borrado bordes tablero
BAND_HALFWIDTH = 8
BAND_SAMPLE_STEP = 6
BORDER_MEAN_THRESH = 18.0
BORDER_TEXTURE_THRESH = 10.0


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def save_debug(name, img):
    cv2.imwrite(os.path.join(DEBUG_DIR, name), img)


def line_angle_deg(x1, y1, x2, y2):
    ang = math.degrees(math.atan2(y2 - y1, x2 - x1))
    if ang < 0:
        ang += 180
    return ang


def classify_segment(x1, y1, x2, y2, tol_deg=ANGLE_TOL_DEG):
    ang = line_angle_deg(x1, y1, x2, y2)
    if ang <= tol_deg or ang >= 180 - tol_deg:
        return "h"
    if abs(ang - 90) <= tol_deg:
        return "v"
    return None


def build_grid_color_mask(img, target_bgr=TARGET_BGR, tol=JPEG_TOL, max_gray=MAX_GRAY):
    tb, tg, tr = [int(x) for x in target_bgr]
    b, g, r = cv2.split(img)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    mask_color = (
        (np.abs(b.astype(np.int16) - tb) <= tol) &
        (np.abs(g.astype(np.int16) - tg) <= tol) &
        (np.abs(r.astype(np.int16) - tr) <= tol)
    ).astype(np.uint8) * 255

    mask_dark = (gray <= max_gray).astype(np.uint8) * 255

    mask = cv2.bitwise_and(mask_color, mask_dark)
    return mask


def segment_to_normal_form(seg):
    x1, y1, x2, y2 = map(float, seg)
    dx = x2 - x1
    dy = y2 - y1

    angle = math.atan2(dy, dx)
    theta = angle + math.pi / 2.0
    while theta < 0:
        theta += math.pi
    while theta >= math.pi:
        theta -= math.pi

    rho = x1 * math.cos(theta) + y1 * math.sin(theta)

    if rho < 0:
        rho = -rho
        theta += math.pi
        if theta >= math.pi:
            theta -= math.pi

    return rho, theta


def canonical_theta(theta, kind):
    deg = math.degrees(theta)
    if kind == "h":
        return deg
    if deg > 90:
        deg -= 180
    return deg


def point_projection_on_axis(x, y, axis_dx, axis_dy):
    return x * axis_dx + y * axis_dy


def segment_axis_interval(seg):
    x1, y1, x2, y2 = map(float, seg)
    dx = x2 - x1
    dy = y2 - y1
    norm = math.hypot(dx, dy)

    if norm < 1e-6:
        return 0.0, 0.0, (1.0, 0.0)

    ux = dx / norm
    uy = dy / norm

    p1 = point_projection_on_axis(x1, y1, ux, uy)
    p2 = point_projection_on_axis(x2, y2, ux, uy)

    return min(p1, p2), max(p1, p2), (ux, uy)


def intervals_close(a1, a2, b1, b2, max_gap):
    if b1 > a2:
        return (b1 - a2) <= max_gap
    if a1 > b2:
        return (a1 - b2) <= max_gap
    return True


def merge_collinear_segments(segments, kind):
    if not segments:
        return []

    enriched = []
    for seg in segments:
        rho, theta = segment_to_normal_form(seg)
        theta_c = canonical_theta(theta, kind)
        tmin, tmax, _ = segment_axis_interval(seg)
        enriched.append({
            "seg": seg,
            "rho": rho,
            "theta_c": theta_c,
            "tmin": tmin,
            "tmax": tmax,
        })

    used = [False] * len(enriched)
    groups = []

    for i in range(len(enriched)):
        if used[i]:
            continue

        used[i] = True
        group = [enriched[i]]
        changed = True

        while changed:
            changed = False
            group_rho = np.mean([g["rho"] for g in group])
            group_theta = np.mean([g["theta_c"] for g in group])
            group_tmin = min(g["tmin"] for g in group)
            group_tmax = max(g["tmax"] for g in group)

            for j in range(len(enriched)):
                if used[j]:
                    continue

                cand = enriched[j]
                if abs(cand["rho"] - group_rho) > RHO_TOL:
                    continue
                if abs(cand["theta_c"] - group_theta) > THETA_TOL_DEG:
                    continue
                if not intervals_close(group_tmin, group_tmax, cand["tmin"], cand["tmax"], ENDPOINT_GAP):
                    continue

                used[j] = True
                group.append(cand)
                changed = True

        groups.append(group)

    merged = []
    for group in groups:
        pts = []
        for g in group:
            x1, y1, x2, y2 = g["seg"]
            pts.append((x1, y1))
            pts.append((x2, y2))

        pts = np.array(pts, dtype=np.float32)
        vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).flatten()
        axis = np.array([vx, vy], dtype=np.float32)
        axis /= np.linalg.norm(axis)

        projections = []
        for x, y in pts:
            projections.append((x - x0) * axis[0] + (y - y0) * axis[1])

        tmin = float(np.min(projections))
        tmax = float(np.max(projections))

        p1 = np.array([x0, y0]) + tmin * axis
        p2 = np.array([x0, y0]) + tmax * axis

        merged.append((
            int(round(p1[0])),
            int(round(p1[1])),
            int(round(p2[0])),
            int(round(p2[1]))
        ))

    return merged


def clip_line_to_image(seg, w, h):
    x1, y1, x2, y2 = map(float, seg)
    dx = x2 - x1
    dy = y2 - y1

    points = []

    if abs(dx) > 1e-6:
        t = (0 - x1) / dx
        y = y1 + t * dy
        if 0 <= y < h:
            points.append((0, int(round(y))))

        t = ((w - 1) - x1) / dx
        y = y1 + t * dy
        if 0 <= y < h:
            points.append((w - 1, int(round(y))))

    if abs(dy) > 1e-6:
        t = (0 - y1) / dy
        x = x1 + t * dx
        if 0 <= x < w:
            points.append((int(round(x)), 0))

        t = ((h - 1) - y1) / dy
        x = x1 + t * dx
        if 0 <= x < w:
            points.append((int(round(x)), h - 1))

    uniq = []
    for p in points:
        if p not in uniq:
            uniq.append(p)

    if len(uniq) < 2:
        return None

    best = None
    best_d = -1
    for i in range(len(uniq)):
        for j in range(i + 1, len(uniq)):
            d = (uniq[i][0] - uniq[j][0]) ** 2 + (uniq[i][1] - uniq[j][1]) ** 2
            if d > best_d:
                best_d = d
                best = (uniq[i], uniq[j])

    return best[0][0], best[0][1], best[1][0], best[1][1]


def line_center(seg):
    x1, y1, x2, y2 = seg
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def pick_outermost_lines(h_lines, v_lines):
    top = bottom = left = right = None

    if h_lines:
        top = min(h_lines, key=lambda s: line_center(s)[1])
        bottom = max(h_lines, key=lambda s: line_center(s)[1])

    if v_lines:
        left = min(v_lines, key=lambda s: line_center(s)[0])
        right = max(v_lines, key=lambda s: line_center(s)[0])

    return top, bottom, left, right


def sample_line_bands(img, seg, band_halfwidth=6, sample_step=8):
    x1, y1, x2, y2 = map(float, seg)
    dx = x2 - x1
    dy = y2 - y1
    length = math.hypot(dx, dy)

    if length < 1e-6:
        return None, None

    ux = dx / length
    uy = dy / length
    nx = -uy
    ny = ux

    pts_a = []
    pts_b = []

    h, w = img.shape[:2]
    n_samples = max(10, int(length // sample_step))

    for i in range(n_samples + 1):
        t = i / max(1, n_samples)
        px = x1 + t * dx
        py = y1 + t * dy

        for d in range(2, band_halfwidth + 1):
            ax = int(round(px + nx * d))
            ay = int(round(py + ny * d))
            bx = int(round(px - nx * d))
            by = int(round(py - ny * d))

            if 0 <= ax < w and 0 <= ay < h:
                pts_a.append(img[ay, ax])
            if 0 <= bx < w and 0 <= by < h:
                pts_b.append(img[by, bx])

    if len(pts_a) < 20 or len(pts_b) < 20:
        return None, None

    return np.array(pts_a, dtype=np.float32), np.array(pts_b, dtype=np.float32)


def band_stats_lab(samples_bgr):
    if samples_bgr is None or len(samples_bgr) == 0:
        return None

    arr = samples_bgr.reshape(-1, 1, 3).astype(np.uint8)
    lab = cv2.cvtColor(arr, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)

    return {
        "mean": np.mean(lab, axis=0),
        "std": np.std(lab, axis=0),
    }


def bands_are_different(samples_a, samples_b, mean_thresh=18.0, texture_thresh=10.0):
    st_a = band_stats_lab(samples_a)
    st_b = band_stats_lab(samples_b)

    if st_a is None or st_b is None:
        return False

    mean_diff = np.linalg.norm(st_a["mean"] - st_b["mean"])
    tex_diff = np.linalg.norm(st_a["std"] - st_b["std"])

    return (mean_diff > mean_thresh) or (tex_diff > texture_thresh)


def filter_board_border_lines(img, h_lines, v_lines):
    top, bottom, left, right = pick_outermost_lines(h_lines, v_lines)

    to_remove = set()
    candidates = []

    if top is not None:
        candidates.append(top)
    if bottom is not None:
        candidates.append(bottom)
    if left is not None:
        candidates.append(left)
    if right is not None:
        candidates.append(right)

    for seg in candidates:
        samples_a, samples_b = sample_line_bands(
            img,
            seg,
            band_halfwidth=BAND_HALFWIDTH,
            sample_step=BAND_SAMPLE_STEP
        )

        if samples_a is None or samples_b is None:
            continue

        if bands_are_different(
            samples_a,
            samples_b,
            mean_thresh=BORDER_MEAN_THRESH,
            texture_thresh=BORDER_TEXTURE_THRESH
        ):
            to_remove.add(seg)

    h_filtered = [s for s in h_lines if s not in to_remove]
    v_filtered = [s for s in v_lines if s not in to_remove]

    return h_filtered, v_filtered, list(to_remove)


def save_border_debug(img, h_lines, v_lines, removed, out_path):
    dbg = img.copy()

    for s in h_lines:
        cv2.line(dbg, (s[0], s[1]), (s[2], s[3]), (0, 255, 0), 2)
    for s in v_lines:
        cv2.line(dbg, (s[0], s[1]), (s[2], s[3]), (255, 0, 0), 2)
    for s in removed:
        cv2.line(dbg, (s[0], s[1]), (s[2], s[3]), (0, 0, 255), 3)

    cv2.imwrite(out_path, dbg)


def detect_segments(mask, expected_kind):
    lines = cv2.HoughLinesP(
        mask,
        rho=1,
        theta=np.pi / 180,
        threshold=HOUGH_THRESHOLD,
        minLineLength=MIN_LINE_LENGTH,
        maxLineGap=MAX_LINE_GAP
    )

    segments = []
    if lines is None:
        return segments

    for line in lines:
        x1, y1, x2, y2 = line[0]
        kind = classify_segment(x1, y1, x2, y2)
        if kind == expected_kind:
            segments.append((x1, y1, x2, y2))

    return segments


def main():
    ensure_dir(DEBUG_DIR)

    img = cv2.imread(IMAGE_PATH)
    if img is None:
        raise FileNotFoundError(f"No se pudo abrir la imagen: {IMAGE_PATH}")

    if CROP_BOTTOM > 0:
        img = img[CROP_TOP:-CROP_BOTTOM, :]
    else:
        img = img[CROP_TOP:, :]

    h, w = img.shape[:2]

    mask = build_grid_color_mask(img)
    save_debug("01_grid_color_mask.png", mask)

    # separación morfológica ligera para favorecer familias H/V
    kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 1))
    kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 9))

    h_mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_h)
    v_mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_v)

    save_debug("02_h_mask.png", h_mask)
    save_debug("03_v_mask.png", v_mask)

    h_segments = detect_segments(h_mask, "h")
    v_segments = detect_segments(v_mask, "v")

    raw_debug = img.copy()
    for seg in h_segments:
        cv2.line(raw_debug, (seg[0], seg[1]), (seg[2], seg[3]), (0, 255, 0), 2)
    for seg in v_segments:
        cv2.line(raw_debug, (seg[0], seg[1]), (seg[2], seg[3]), (255, 0, 0), 2)
    save_debug("04_raw_segments.png", raw_debug)

    h_merged = merge_collinear_segments(h_segments, "h")
    v_merged = merge_collinear_segments(v_segments, "v")

    merged_debug = img.copy()
    for seg in h_merged:
        cv2.line(merged_debug, (seg[0], seg[1]), (seg[2], seg[3]), (0, 255, 0), 2)
    for seg in v_merged:
        cv2.line(merged_debug, (seg[0], seg[1]), (seg[2], seg[3]), (255, 0, 0), 2)
    save_debug("05_merged_segments.png", merged_debug)

    h_filtered, v_filtered, removed = filter_board_border_lines(img, h_merged, v_merged)
    save_border_debug(
        img,
        h_filtered,
        v_filtered,
        removed,
        os.path.join(DEBUG_DIR, "06_border_filtered.png")
    )

    grid_debug = img.copy()
    for seg in h_filtered:
        clipped = clip_line_to_image(seg, w, h)
        if clipped is not None:
            cv2.line(grid_debug, (clipped[0], clipped[1]), (clipped[2], clipped[3]), (0, 255, 0), 2)

    for seg in v_filtered:
        clipped = clip_line_to_image(seg, w, h)
        if clipped is not None:
            cv2.line(grid_debug, (clipped[0], clipped[1]), (clipped[2], clipped[3]), (255, 0, 0), 2)

    save_debug("07_grid.png", grid_debug)

    print("Proceso completado.")
    print("Debug en:", DEBUG_DIR)


if __name__ == "__main__":
    main()