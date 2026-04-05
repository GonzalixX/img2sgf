import cv2
import numpy as np
import os

def analyze_image(path):
    print(f"\nAnalizando: {path}")
    img = cv2.imread(path)
    if img is None:
        print("Error al cargar imagen.")
        return
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    print(f"Dimensiones: {width}x{height}")

    # Detectar bordes
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    
    # Detectar líneas usando HoughLinesP
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=100, minLineLength=width//4, maxLineGap=10)
    
    if lines is not None:
        h_lines = []
        v_lines = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            if abs(y1 - y2) < 5: # Horizontal
                h_lines.append(y1)
            elif abs(x1 - x2) < 5: # Vertical
                v_lines.append(x1)
        
        print(f"Lineas horizontales detectadas: {len(h_lines)}")
        print(f"Lineas verticales detectadas: {len(v_lines)}")
        
        # Agrupar líneas cercanas
        def group_lines(lines):
            if not lines: return []
            lines.sort()
            groups = [[lines[0]]]
            for i in range(1, len(lines)):
                if lines[i] - lines[i-1] < 10:
                    groups[-1].append(lines[i])
                else:
                    groups.append([lines[i]])
            return [int(np.mean(g)) for g in groups]

        unique_h = group_lines(h_lines)
        unique_v = group_lines(v_lines)
        
        print(f"Líneas horizontales únicas: {len(unique_h)} (Ruta: {unique_h})")
        print(f"Líneas verticales únicas: {len(unique_v)} (Ruta: {unique_v})")

        # Detectar piedras (negras y blancas) usando círculos de Hough
        circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1, minDist=20, param1=50, param2=30, minRadius=10, maxRadius=50)
        if circles is not None:
            print(f"Piedras detectadas: {len(circles[0])}")
        else:
            print("No se detectaron círculos (piedras).")

capturas_dir = r"C:\Users\gonza\Documents\Proyectos\go\img2sgf\capturas"
for f in os.listdir(capturas_dir):
    if f.endswith(".jpeg") or f.endswith(".jpg"):
        analyze_image(os.path.join(capturas_dir, f))
