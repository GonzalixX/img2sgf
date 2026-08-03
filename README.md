# img2sgf - Reconocimiento de tsumegos para KaTrain

Convierte capturas de pantalla de problemas de Go (vista **parcial** del
tablero, en perspectiva) en archivos SGF listos para analizar en KaTrain.

## Qué hace

- Aísla el tablero por la textura de madera del goban (ignora barras de UI,
  fondo y notch del móvil).
- Estima los dos **puntos de fuga** de la cuadrícula y rectifica el tablero a
  vista cenital, aunque solo se vea un trozo.
- Decide qué lados visibles son el **borde real** del goban (por continuidad de
  las líneas perpendiculares y por el grosor de la línea de borde).
- Sitúa la vista parcial en el tablero **19x19** absoluto y clasifica las
  piedras.
- Escribe el SGF y, opcionalmente, lo abre en KaTrain.

## Uso

```bash
uv run src/main.py                    # procesa todas las imágenes de capturas/
uv run src/main.py foto.jpeg          # una sola imagen
uv run src/main.py --open foto.jpeg   # y la abre en KaTrain
```

Modo vigilante (deja la captura en `capturas/` y aparece el SGF solo):

```bash
uv run src/watcher.py
```

o doble clic en `lanzar_vigilante.bat`.

## Estructura

- `src/detector.py` — motor de visión (rectificado, rejilla, bordes, piedras).
- `src/main.py` — CLI, generación de SGF e imágenes de depuración.
- `src/watcher.py` — vigila `capturas/` y procesa lo que aparezca.
- `capturas/` — imágenes de entrada (`procesado/` y `fallidas/` tras vigilarlas).
- `sgf_output/` — SGF generados.
- `debug/<imagen>/` — pasos intermedios; `06_overlay.png` (rejilla y piedras
  sobre la foto) y `07_board.png` (tablero 19x19 reconstruido) son los útiles
  para revisar de un vistazo.
- `tests/` — regresión y robustez; `tests/muestras/` es el corpus de referencia
  versionado (13 capturas verificadas a mano), independiente de `capturas/`
  porque el vigilante vacía la bandeja de entrada.

## Estado

13/13 capturas de prueba correctas, verificadas una a una. Detalles del
algoritmo, resultados y limitaciones en [ESTADO_PROYECTO.md](ESTADO_PROYECTO.md).

## Requisitos

Python 3.13 y `uv sync` (opencv-python, numpy, pillow, watchdog).
