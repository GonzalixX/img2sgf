# Estado del proyecto img2sgf

## Objetivo

Convertir capturas de **problemas de Go (tsumego)** de la app del movil en
archivos SGF para abrirlos en KaTrain.  La entrada es SIEMPRE una vista
**parcial** del tablero (una esquina), en perspectiva 3D y con la UI del juego
encima.

## Estado: **funcionando** (13/13 capturas correctas)

`uv run tests/test_detection.py` compara la deteccion con la referencia
verificada a mano en `tests/expected.json`.

```
13/13 capturas correctas
```

`uv run tests/test_robustness.py` repite cada captura con variaciones
(reescalado, recompresion JPEG, brillo, contraste, recortes):

```
escala 0.60 13/13   escala 0.80 13/13   escala 1.47 13/13
jpeg q40    13/13   jpeg q25    13/13
brillo +18  13/13   brillo -18  13/13
contraste 1.15 13/13   contraste 0.88 13/13
recorte sup 8% 13/13   recorte inf 8% 13/13
recorte izq 6%  6/13   recorte der 6% 11/13   recorte 4 lados 8/13

168/182 correctas | 14 abstenciones | 0 ERRORES
```

Las 14 abstenciones son recortes agresivos que **borran la prueba** de donde
esta el borde del tablero: el programa lo dice ("no se puede situar en el
tablero") en vez de inventarse una posicion.  Cero colocaciones erroneas.

---

## Pipeline (`src/detector.py`)

```
imagen
 → Params()            parametros por captura: escala y tono de madera medidos
 → board_region()      madera del goban + piedras (excluye barras de UI y fondo)
 → line_response()     blackhat: lineas oscuras finas, sin bordes de piedra
 → detect_segments()   HoughLinesP dentro del tablero
 → split_families()    dos familias: casi-horizontales / casi-verticales
 → fit_vp()            RANSAC: un punto de fuga por familia
 → rect_from_vps()     homografia que lleva los dos puntos de fuga al infinito
                       => vista cenital con reticulo uniforme
 → _peaks/fit_lattice  paso y fase de la cuadricula (RANSAC 1D)
 → fit_homography_lattice + normalize_axes
                       => modelo (i,j) del reticulo <-> pixeles de la imagen
 → existing_lines()    recorta lineas fantasma y extiende a lineas no detectadas
 → decide_edge()       que lados son BORDE REAL del goban (ver abajo)
 → RectView            vista cenital de la zona visible, celda = 60 px
 → stone_masks + classify_stones   piedras B/W por interseccion
 → detect_hoshi()      puntos estrella (anclaje de respaldo y verificacion)
 → resolve_offsets()   coloca la vista parcial dentro del 19x19
 → write_sgf()         (en src/main.py)
```

### Por que puntos de fuga

La app dibuja el tablero en perspectiva: las verticales convergen.  Estimando
los dos puntos de fuga se obtiene la homografia exacta del plano del tablero,
sin depender de detectar sus esquinas (que casi nunca se ven).  Con eso el
reticulo queda uniforme y todo lo demas es medir sobre una vista cenital.

### Como se decide si un lado es el borde real del goban

Dos criterios independientes (`decide_edge`):

1. **Franja exterior.**  Se mira la banda de tablero que hay justo por fuera de
   la ultima linea.  Si las lineas PERPENDICULARES continuan por ella, el
   tablero sigue y la imagen esta cortada.  Si solo hay madera lisa, es el
   borde.  La franja solo se considera visible si su color coincide con el de
   la madera del propio tablero (asi la barra de UI, que es del mismo tono pero
   mas oscura, no se confunde con el goban).
2. **Grosor de la linea.**  En este juego la linea del borde se dibuja mucho
   mas gruesa (medido: 10-16 px frente a 2-3 px de las interiores).  Se usa
   cuando la franja no es visible.  Se exige medir el grosor completo, con
   madera a ambos lados, porque medir "media linea" producia falsos positivos.

En las 13 capturas salen siempre **exactamente dos bordes reales formando
esquina**, que es lo esperable en tsumegos de esquina.

### Anclaje absoluto (donde cae la vista en el 19x19)

`resolve_offsets`: los bordes reales dan el indice absoluto (0 o 18).  Si falta
anclaje en un eje se usan los **hoshi** detectados por votacion (un hoshi
verdadero cae en fila y columna de {3,9,15}); se exige un ganador unico.  Si
tampoco, se aborta con un mensaje claro en vez de adivinar.

Los hoshi detectados sirven ademas de **verificacion independiente**: en las 13
capturas, todos los hoshi detectados caen en un punto estrella real con la
colocacion calculada (`hoshi_conflict` vacio).

### Constantes relativas, no absolutas

Los umbrales de color se expresan como fraccion del tono de madera medido en
cada captura (`Params.v_ref`) y los tamanos de kernel como fraccion de la
resolucion (`Params.scale`).  Por eso aguanta reescalados y cambios de brillo.
El notch negro del movil se descarta porque una piedra negra nunca es negro
puro (V mediana ~0.16*v_ref) y el notch cubre mas de una celda.

---

## Uso

```bash
uv run src/main.py                    # procesa todo capturas/
uv run src/main.py foto.jpeg          # una imagen
uv run src/main.py --open foto.jpeg   # y la abre en KaTrain
uv run src/watcher.py                 # vigila capturas/ (o lanzar_vigilante.bat)
uv run src/watcher.py --katrain       # ademas abre cada SGF en KaTrain
```

El vigilante mueve las imagenes procesadas a `capturas/procesado/` y las
fallidas a `capturas/fallidas/`.  En `debug/<nombre>/` quedan las imagenes
intermedias, incluida `06_overlay.png` (rejilla y piedras sobre la foto) y
`07_board.png` (tablero 19x19 reconstruido) para revisar de un vistazo.

## Tests

```bash
uv run tests/test_detection.py    # regresion contra la referencia verificada
uv run tests/test_robustness.py   # variaciones de escala/JPEG/brillo/recorte
uv run tests/make_expected.py     # regenerar la referencia (¡solo tras revisar!)
```

El corpus vive en `tests/muestras/` (versionado), no en `capturas/`: el
vigilante vacia la bandeja de entrada y los tests se quedarian sin material.
`test_robustness.py` devuelve error solo si alguna variante coloca mal algo;
las abstenciones ("no se puede situar en el tablero") se cuentan aparte.

## Limitaciones conocidas

- Si el encuadre corta el margen de madera de la esquina y ademas tapa el borde,
  no hay como anclar la posicion: el programa avisa en vez de inventar.
- Asume tablero 19x19 (los tsumegos de esta app lo son).
- Pensado para las capturas de ESTE juego (paleta y estilo de dibujo fijos).
