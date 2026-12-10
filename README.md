<p align="center">
  <img src="docs/media/banner.svg" alt="img2sgf: from a phone screenshot of a Go problem to an SGF file, with classic computer vision" width="100%"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white" alt="Python 3.13"/>
  <img src="https://img.shields.io/badge/OpenCV-classic_CV-5C3EE8?logo=opencv&logoColor=white" alt="OpenCV"/>
  <img src="https://img.shields.io/badge/no_deep_learning-0_weights-7dcfff" alt="No deep learning"/>
  <img src="https://img.shields.io/badge/test_corpus-13%2F13-3fb950" alt="13/13 correct"/>
  <img src="https://img.shields.io/badge/robustness-0_wrong_placements-3fb950" alt="0 wrong placements"/>
  <img src="https://img.shields.io/badge/uv-managed-DE5FE9?logo=uv&logoColor=white" alt="uv"/>
</p>

<p align="center">
  Turns screenshots of <b>Go problems (tsumego)</b> from a mobile app into <b>SGF files</b> ready to analyse in <a href="https://github.com/sanderland/katrain">KaTrain</a>.<br/>
  The input is always the hard case: a <b>partial</b> board, drawn <b>in 3D perspective</b>, with the app's UI on top.
</p>

<p align="center">
  <img src="docs/media/hero.png" alt="Left: the phone screenshot. Middle: the detected perspective lattice and classified stones drawn over it. Right: the reconstructed 19×19 board placed in the correct corner" width="100%"/>
</p>

## 🎬 The pipeline, step by step

<p align="center">
  <img src="docs/media/pipeline.gif" alt="Animated walk-through of the eight stages: wood mask, line filter, vanishing points, top-down view, stone classification, overlay, final 19×19 board" width="720"/>
</p>

```mermaid
flowchart LR
  A["📱 Screenshot"] --> B["Wood mask<br/>(goban vs UI)"]
  B --> C["Black-hat + Hough<br/>thin grid lines"]
  C --> D["2 vanishing points<br/>(RANSAC)"]
  D --> E["Homography →<br/>top-down view"]
  E --> F["1-D RANSAC<br/>lattice pitch + phase"]
  F --> G["Real edge or crop?<br/>outer strip + line width"]
  G --> H["Stones B/W<br/>per intersection"]
  H --> I["Hoshi vote +<br/>edge anchoring"]
  I --> J["📄 SGF → KaTrain"]
```

| Stage | What happens | Why it is hard |
|---|---|---|
| **Board region** | Isolates the goban by the colour of its wood, ignoring UI bars, background and the phone's notch | The UI bar has almost the same hue as the board |
| **Line response** | Black-hat morphology keeps thin dark lines and drops stone edges; `HoughLinesP` inside the board | Stones are also dark and round |
| **Vanishing points** | Lines split into two families; RANSAC fits one vanishing point per family | Only a corner of the board is visible, so its corners can't be used |
| **Rectification** | A homography sends both vanishing points to infinity → uniform top-down lattice | |
| **Lattice fit** | Pitch and phase by 1-D RANSAC; phantom lines trimmed, missing lines extended | Occluded and partially drawn lines |
| **Real edge?** | Two independent tests: do perpendicular lines continue past the last line, and is that line drawn thick (10-16 px vs 2-3 px)? | A cropped board looks like an edge |
| **Stones** | Black / white classification on a 60 px-per-cell top-down view | Shadows, highlights, JPEG artefacts |
| **Anchoring** | Real edges give absolute indices (0 or 18); otherwise detected **hoshi** vote for the placement, with a unique winner required | A partial view could sit anywhere on 19×19 |

All colour thresholds are **relative to the wood tone measured in each screenshot**, and kernel sizes are fractions of the resolution, which is why it survives rescaling and brightness changes. Full algorithm notes (in Spanish): [`ESTADO_PROYECTO.md`](ESTADO_PROYECTO.md).

## 📊 Results

**13 / 13** reference screenshots reconstructed exactly, each verified by hand (`tests/expected.json`). In every one the detected hoshi also land on real star points: an independent check of the placement.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/robustness-dark.svg"/>
    <img src="docs/media/robustness-light.svg" alt="Robustness test: every perturbation of scale, JPEG quality, brightness and contrast gives 13/13; aggressive crops make the tool abstain, never place stones wrong" width="760"/>
  </picture>
</p>

`tests/test_robustness.py` replays the corpus with rescaling, JPEG recompression, brightness, contrast and crops: **168 / 182 correct, 14 abstentions, 0 errors**. The 14 abstentions are aggressive crops that erase the evidence of where the board edge is; the program says *"cannot place this on the board"* instead of inventing a position.

<p align="center">
  <img src="docs/media/more-examples.png" alt="Two more screenshots with their detection overlays and reconstructed boards" width="100%"/>
</p>

## 🚀 Usage

Requires Python 3.13 and [`uv`](https://docs.astral.sh/uv/) (`uv sync` installs opencv-python, numpy, pillow and watchdog).

```bash
uv run src/main.py                    # process every image in capturas/
uv run src/main.py photo.jpeg         # a single image
uv run src/main.py --open photo.jpeg  # ...and open it in KaTrain
```

**Watcher mode**: drop a screenshot into `capturas/` and the SGF appears on its own.

```bash
uv run src/watcher.py                 # or double-click lanzar_vigilante.bat
uv run src/watcher.py --katrain       # also open each SGF in KaTrain
```

The output is a standard SGF with the position set up and the side to move:

```
(;FF[4]GM[1]SZ[19]CA[UTF-8]AB[ar][bk][bm][bp][br][cm][cr][dm][dp][dq][dr][en][eo]AW[ao][aq][bn][bq][cn][cp][cq][dn][do]PL[B])
```

## 🧪 Tests

```bash
uv run tests/test_detection.py    # regression against the hand-verified reference
uv run tests/test_robustness.py   # scale / JPEG / brightness / crop variants
uv run tests/make_expected.py     # regenerate the reference (only after reviewing!)
```

## 📁 Structure

| Path | Content |
|---|---|
| `src/detector.py` | The vision engine: rectification, lattice, edges, stones, anchoring |
| `src/main.py` | CLI, SGF writer and debug images |
| `src/watcher.py` | Watches `capturas/` and processes whatever lands there |
| `capturas/` | Input inbox (`procesado/` and `fallidas/` after the watcher runs) |
| `sgf_output/` | Generated SGF files |
| `debug/<image>/` | Every intermediate step; `06_overlay.png` and `07_board.png` are the ones to check at a glance |
| `tests/muestras/` | Versioned reference corpus (13 hand-checked screenshots), separate from the inbox |

## ⚠️ Known limitations

- If the framing cuts off the wooden margin of the corner **and** hides the edge, there is nothing to anchor the position on: the program warns instead of guessing.
- Assumes a 19×19 board (the problems in this app always are).
- Tuned for the screenshots of one specific app (fixed palette and drawing style).

<p align="center"><sub>Built by <a href="https://github.com/GonzalixX">@GonzalixX</a> · Madrid</sub></p>
