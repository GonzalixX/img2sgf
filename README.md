# img2sgf - Go Board Recognition for KaTrain

Este proyecto permite convertir capturas de pantalla o fotos de problemas de Go (Tsumego) en archivos SGF para su análisis automático en KaTrain.

## Características principales
- Reconocimiento de piedras blancas y negras mediante visión artificial (OpenCV).
- **Detección de tableros parciales:** Identificación inteligente de esquinas, bordes o zonas centrales para situar el problema correctamente en un tablero de 19x19.
- Integración con KaTrain para apertura automática del análisis.

## Estructura
- `src/`: Código fuente en Python.
- `capturas/`: Carpeta para depositar las imágenes a procesar.
- `sgf_output/`: Archivos SGF generados listos para KaTrain.

## Requisitos (Tentativos)
- Python 3.10+
- OpenCV
- NumPy
- Sabaki SGF Parser (o similar para generar SGF)

## Hoja de Ruta
1. [ ] Script básico de detección de rejilla.
2. [ ] Clasificación de puntos (vacío, negro, blanco).
3. [ ] Lógica de posicionamiento en tablero 19x19 (esquinas/bordes).
4. [ ] Generación de archivo SGF.
5. [ ] Automatización de apertura en KaTrain.
