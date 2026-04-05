import cv2
import numpy as np
import os
import subprocess
import time
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

class GoBoardRecognizer:
    def __init__(self):
        self.letters = "abcdefghijklmnopqrs"
        self.debug_dir = r"C:\Users\gonza\Documents\Proyectos\go\img2sgf\debug"
        self.output_dir = r"C:\Users\gonza\Documents\Proyectos\go\img2sgf\sgf_output"
        self.katrain_path = r"C:\Users\gonza\Documents\Proyectos\go\KaTrain.exe"

    def save_debug(self, img, name):
        if not os.path.exists(self.debug_dir): os.makedirs(self.debug_dir)
        cv2.imwrite(os.path.join(self.debug_dir, name), img)

    def process_image(self, image_path):
        print(f"\n--- Procesando con Triple Filtro: {os.path.basename(image_path)} ---")
        full_img = cv2.imread(image_path)
        if full_img is None: return None
        filename = os.path.basename(image_path)
        
        # 1. Recorte de UI y limpieza inicial
        img = full_img[200:-200, :]
        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # --- FILTRO 1 & 2: Rejilla (H y V) ---
        thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 5)
        kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (w//10, 1))
        kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, h//10))
        lines_h_img = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel_h)
        lines_v_img = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel_v)
        
        h_proj = np.sum(lines_h_img, axis=1)
        v_proj = np.sum(lines_v_img, axis=0)

        def get_peaks(proj, min_dist=30):
            limit = np.max(proj) * 0.3
            peaks = []
            for i in range(1, len(proj)-1):
                if proj[i] > limit and proj[i] >= proj[i-1] and proj[i] >= proj[i+1]:
                    if not peaks or i - peaks[-1] > min_dist: peaks.append(i)
            return peaks

        h_peaks = get_peaks(h_proj)
        v_peaks = get_peaks(v_proj)
        
        if len(h_peaks) < 2 or len(v_peaks) < 2: return None
        
        spacing = int(np.mean([np.median(np.diff(h_peaks)), np.median(np.diff(v_peaks))]))
        print(f"Rejilla detectada: {len(h_peaks)}x{len(v_peaks)} (Espaciado: {spacing}px)")

        # --- FILTRO 3: Piedras (Círculos) ---
        # El radio de una piedra suele ser el 40-45% del espaciado
        min_r = int(spacing * 0.3)
        max_r = int(spacing * 0.6)
        
        # Suavizado para mejorar detección de círculos
        blurred = cv2.medianBlur(gray, 5)
        circles = cv2.HoughCircles(blurred, cv2.HOUGH_GRADIENT, dp=1.2, minDist=spacing*0.8,
                                  param1=50, param2=30, minRadius=min_r, maxRadius=max_r)
        
        stones = [] # Almacenará (x, y, color)
        if circles is not None:
            circles = np.uint16(np.around(circles))
            for c in circles[0, :]:
                cx, cy, r = c
                # Determinar color por el centro del círculo
                mask = np.zeros(gray.shape, dtype=np.uint8)
                cv2.circle(mask, (cx, cy), int(r*0.5), 255, -1)
                mean_val = cv2.mean(gray, mask=mask)[0]
                color = 'B' if mean_val < 100 else 'W' if mean_val > 180 else None
                if color: stones.append((cx, cy, color))

        # --- RECONSTRUCCIÓN FINAL ---
        board_data = []
        debug_img = img.copy()
        
        # Dibujar rejilla en debug
        for py in h_peaks: cv2.line(debug_img, (0, py), (w, py), (200, 200, 200), 1)
        for px in v_peaks: cv2.line(debug_img, (px, 0), (px, h), (200, 200, 200), 1)

        for py in h_peaks:
            row = []
            for px in v_peaks:
                # Buscar si hay algún círculo cerca de esta intersección
                found_stone = '.'
                for sx, sy, sc in stones:
                    dist = np.sqrt((px-sx)**2 + (py-sy)**2)
                    if dist < spacing * 0.4:
                        found_stone = sc
                        break
                
                row.append(found_stone)
                # Dibujar debug
                mark_color = (0, 255, 0) # Verde = Vacío
                if found_stone == 'B': mark_color = (0, 0, 255)
                elif found_stone == 'W': mark_color = (255, 0, 0)
                cv2.circle(debug_img, (px, py), 10, mark_color, -1 if found_stone != '.' else 1)
            board_data.append(row)

        self.save_debug(debug_img, f"final_recognition_{filename}")

        # Mapeo a 19x19
        edge_t = h_peaks[0] > spacing * 0.7
        edge_l = v_peaks[0] > spacing * 0.7
        r_off = 0 if edge_t else (19 - len(h_peaks)) // 2
        c_off = 0 if edge_l else (19 - len(v_peaks)) // 2
        
        sgf_path = os.path.join(self.output_dir, filename.split('.')[0] + ".sgf")
        self.write_sgf(board_data, r_off, c_off, sgf_path)
        return sgf_path

    def write_sgf(self, board, r_off, c_off, path):
        sgf = "(;GM[1]FF[4]SZ[19]"
        aw, ab = "", ""
        for i, row in enumerate(board):
            for j, val in enumerate(row):
                r, c = r_off + i, c_off + j
                if 0 <= r < 19 and 0 <= c < 19:
                    pos = f"[{self.letters[c]}{self.letters[r]}]"
                    if val == 'W': aw += f"AW{pos}"
                    elif val == 'B': ab += f"AB{pos}"
        sgf += aw + ab + ")"
        with open(path, "w") as f: f.write(sgf)
        print(f"SGF listo: {os.path.basename(path)}")

    def open_in_katrain(self, sgf_path):
        subprocess.Popen([self.katrain_path, sgf_path])

class NewImageHandler(FileSystemEventHandler):
    def __init__(self, recognizer): self.recognizer = recognizer
    def on_created(self, event):
        if not event.is_directory and event.src_path.lower().endswith(('.png', '.jpg', '.jpeg')):
            time.sleep(2)
            sgf = self.recognizer.process_image(event.src_path)
            if sgf: self.recognizer.open_in_katrain(sgf)

if __name__ == "__main__":
    import sys
    rec = GoBoardRecognizer()
    path = r"C:\Users\gonza\Documents\Proyectos\go\img2sgf\capturas"
    
    if "--once" in sys.argv:
        for f in os.listdir(path):
            if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                rec.process_image(os.path.join(path, f))
    else:
        print(f"WATCHER ACTIVO: {path}")
        observer = Observer()
        observer.schedule(NewImageHandler(rec), path, recursive=False)
        observer.start()
        try:
            while True: time.sleep(1)
        except KeyboardInterrupt:
            observer.stop()
        observer.join()
