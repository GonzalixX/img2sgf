import cv2
import numpy as np
import os

class GoBoardRecognizerV6:
    def __init__(self):
        self.letters = "abcdefghijklmnopqrs"
        self.debug_dir = r"C:\Users\gonza\Documents\Proyectos\go\img2sgf\debug"

    def save_debug(self, img, name):
        cv2.imwrite(os.path.join(self.debug_dir, name), img)

    def process(self, image_path):
        img = cv2.imread(image_path)
        if img is None: return
        filename = os.path.basename(image_path)
        
        # --- PASO 1: Máscara de Madera (HSV) ---
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        lower_wood = np.array([10, 30, 50])
        upper_wood = np.array([30, 255, 255])
        wood_mask = cv2.inRange(hsv, lower_wood, upper_wood)
        self.save_debug(wood_mask, f"step1_mask_{filename}")

        # --- PASO 2: Detección de Líneas ---
        # Usamos adaptive threshold sobre el área de la máscara
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        wood_gray = cv2.bitwise_and(gray, gray, mask=wood_mask)
        thresh = cv2.adaptiveThreshold(wood_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 2)
        
        # Morfología para extraer rejilla
        kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (50, 1))
        kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 50))
        lines_h_img = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel_h)
        lines_v_img = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel_v)
        
        self.save_debug(lines_h_img, f"step2_lines_h_{filename}")
        self.save_debug(lines_v_img, f"step2_lines_v_{filename}")

        # Proyecciones y picos
        h_proj = np.sum(lines_h_img, axis=1)
        v_proj = np.sum(lines_v_img, axis=0)

        def find_grid_lines(proj, min_dist=30):
            limit = np.max(proj) * 0.2
            peaks = []
            for i in range(1, len(proj)-1):
                if proj[i] > limit and proj[i] >= proj[i-1] and proj[i] >= proj[i+1]:
                    if not peaks or i - peaks[-1] > min_dist:
                        peaks.append(i)
            return peaks

        h_peaks = find_grid_lines(h_proj)
        v_peaks = find_grid_lines(v_proj)

        if len(h_peaks) < 2 or len(v_peaks) < 2:
            print(f"Error: No se detectaron suficientes líneas en {filename}")
            return

        # Inferencia de espaciado (por si hay líneas tapadas)
        h_spacing = np.median(np.diff(h_peaks))
        v_spacing = np.median(np.diff(v_peaks))
        
        print(f"[{filename}] Espaciado detectado: H={h_spacing:.1f}, V={v_spacing:.1f}")

        # --- PASO 3: Detección de Bordes Reales ---
        # Si hay más de un 60% del espaciado como madera después de la última línea, es un borde.
        # Si la madera se corta antes, es un recorte.
        
        def check_edge(peaks, spacing, mask_proj, is_start=True):
            if is_start:
                margin = peaks[0]
                # Buscar dónde empieza el primer pixel de madera
                wood_start = np.where(mask_proj > 0)[0][0]
                return (peaks[0] - wood_start) > (spacing * 0.4)
            else:
                margin = len(mask_proj) - peaks[-1]
                wood_end = np.where(mask_proj > 0)[0][-1]
                return (wood_end - peaks[-1]) > (spacing * 0.4)

        mask_h_proj = np.sum(wood_mask, axis=1)
        mask_v_proj = np.sum(wood_mask, axis=0)
        
        is_top_edge = check_edge(h_peaks, h_spacing, mask_h_proj, True)
        is_bottom_edge = check_edge(h_peaks, h_spacing, mask_h_proj, False)
        is_left_edge = check_edge(v_peaks, v_spacing, mask_v_proj, True)
        is_right_edge = check_edge(v_peaks, v_spacing, mask_v_proj, False)

        print(f"Bordes detectados: Top={is_top_edge}, Bottom={is_bottom_edge}, Left={is_left_edge}, Right={is_right_edge}")

        # --- PASO 4: Clasificación de Piedras ---
        debug_grid = img.copy()
        board_data = []
        for i, py in enumerate(h_peaks):
            row = []
            for j, px in enumerate(v_peaks):
                # Punto de muestreo
                patch = img[py-5:py+5, px-5:px+5]
                avg_color = np.mean(patch, axis=(0, 1))
                brightness = np.mean(avg_color)
                
                state = '.'
                color = (0, 255, 0) # Verde para vacío
                if brightness < 80: 
                    state = 'B'
                    color = (0, 0, 255) # Rojo para negras
                elif brightness > 190: 
                    state = 'W'
                    color = (255, 0, 0) # Azul para blancas
                
                row.append(state)
                cv2.circle(debug_grid, (px, py), 10, color, 2)
            board_data.append(row)
        
        self.save_debug(debug_grid, f"step3_grid_{filename}")

        # --- PASO 5: Mapeo a 19x19 y SGF ---
        # Si es borde inferior, la última fila es la 19. Si es borde superior, la primera es la 1.
        row_offset = 0
        if is_bottom_edge: row_offset = 19 - len(h_peaks)
        elif not is_top_edge: row_offset = (19 - len(h_peaks)) // 2 # Al centro si no hay pistas
        
        col_offset = 0
        if is_right_edge: col_offset = 19 - len(v_peaks)
        elif not is_left_edge: col_offset = (19 - len(v_peaks)) // 2

        self.write_sgf(board_data, row_offset, col_offset, filename.replace(".jpeg", ".sgf"))

    def write_sgf(self, board, r_off, c_off, name):
        sgf = "(;GM[1]FF[4]SZ[19]"
        aw = ""
        ab = ""
        for i, row in enumerate(board):
            for j, val in enumerate(row):
                r, c = r_off + i, c_off + j
                if 0 <= r < 19 and 0 <= c < 19:
                    pos = f"[{self.letters[c]}{self.letters[r]}]"
                    if val == 'W': aw += f"AW{pos}"
                    elif val == 'B': ab += f"AB{pos}"
        
        sgf += aw + ab + ")"
        path = os.path.join(r"C:\Users\gonza\Documents\Proyectos\go\img2sgf\sgf_output", name)
        with open(path, "w") as f:
            f.write(sgf)
        print(f"SGF guardado: {path}")

if __name__ == "__main__":
    recognizer = GoBoardRecognizerV6()
    capturas_dir = r"C:\Users\gonza\Documents\Proyectos\go\img2sgf\capturas"
    for f in os.listdir(capturas_dir):
        if f.endswith(".jpeg") or f.endswith(".jpg"):
            recognizer.process(os.path.join(capturas_dir, f))
