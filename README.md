<p align="center">
  <img src="docs/media/banner.svg" alt="img2sgf: from a phone screenshot of a Go problem to an SGF file, with classic computer vision" width="100%"/>
</p>

![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)

I do Go problems (tsumego) on a phone app and wanted to review them in [KaTrain](https://github.com/sanderland/katrain), so this script turns the app's screenshots into SGF files. The screenshots only show part of the board, drawn in 3D perspective and with the app's UI on top, so it uses classic computer vision (no neural networks) to find the grid, the stones and which corner of the board you're looking at.

<p align="center">
  <img src="docs/media/hero.png" alt="Left: the phone screenshot. Middle: the detected perspective lattice and classified stones drawn over it. Right: the reconstructed 19×19 board placed in the correct corner" width="100%"/>
</p>

## How it works

<p align="center">
  <img src="docs/media/pipeline.gif" alt="Animated walk-through of the eight stages: wood mask, line filter, vanishing points, top-down view, stone classification, overlay, final 19×19 board" width="720"/>
</p>

| Step | What it does | What makes it tricky |
|---|---|---|
| Board region | Finds the board by the colour of the wood, ignoring the UI bars, the background and the notch | The UI bar has almost the same hue as the board |
| Lines | Black-hat morphology keeps thin dark lines and drops stone edges, then `HoughLinesP` inside the board | Stones are also dark and round |
| Vanishing points | The lines are split into two families and RANSAC fits a vanishing point to each | Only a corner of the board is visible, so its corners can't be used |
| Rectification | A homography sends both vanishing points to infinity, giving a top-down grid | |
| Grid fit | Spacing and offset with a 1-D RANSAC; extra lines are dropped and missing ones filled in | Occluded and partially drawn lines |
| Real edge? | Two checks: whether the perpendicular lines continue past the last line, and whether that line is drawn thick (10-16 px vs 2-3 px) | A cropped board looks like an edge |
| Stones | Black/white classification on the top-down view at 60 px per cell | Shadows, highlights, JPEG artefacts |
| Placement | A real edge gives the absolute index (0 or 18); otherwise the star points (hoshi) vote, and there has to be a single winner | A partial view could sit anywhere on 19×19 |

Colour thresholds are relative to the wood tone of each screenshot and kernel sizes are fractions of the resolution, so rescaling or changing the brightness doesn't break it. Full algorithm notes (in Spanish): [`ESTADO_PROYECTO.md`](ESTADO_PROYECTO.md).

## Results

All 13 reference screenshots come out exactly right (checked by hand, `tests/expected.json`), and in all of them the detected hoshi fall on real star points, which is a separate check that the placement is right.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/robustness-dark.svg"/>
    <img src="docs/media/robustness-light.svg" alt="Robustness test: every perturbation of scale, JPEG quality, brightness and contrast gives 13/13; aggressive crops make the tool abstain, never place stones wrong" width="760"/>
  </picture>
</p>

`tests/test_robustness.py` runs the same screenshots again with rescaling, JPEG recompression, brightness, contrast and crops: 168 of 182 correct, 14 skipped and 0 wrong. The skipped ones are heavy crops where there's no way to tell where the edge is, and in that case the program says it can't place the position instead of guessing.

<p align="center">
  <img src="docs/media/more-examples.png" alt="Two more screenshots with their detection overlays and reconstructed boards" width="100%"/>
</p>

## Usage

Requires Python 3.13 and [`uv`](https://docs.astral.sh/uv/) (`uv sync` installs opencv-python, numpy, pillow and watchdog).

```bash
uv run src/main.py                    # process every image in capturas/
uv run src/main.py photo.jpeg         # a single image
uv run src/main.py --open photo.jpeg  # ...and open it in KaTrain
```

There is also a watcher: drop a screenshot into `capturas/` and the SGF shows up by itself.

```bash
uv run src/watcher.py                 # or double-click lanzar_vigilante.bat
uv run src/watcher.py --katrain       # also open each SGF in KaTrain
```

The output is a normal SGF with the position and the side to move:

```
(;FF[4]GM[1]SZ[19]CA[UTF-8]AB[ar][bk][bm][bp][br][cm][cr][dm][dp][dq][dr][en][eo]AW[ao][aq][bn][bq][cn][cp][cq][dn][do]PL[B])
```

## Tests

```bash
uv run tests/test_detection.py    # regression against the hand-verified reference
uv run tests/test_robustness.py   # scale / JPEG / brightness / crop variants
uv run tests/make_expected.py     # regenerate the reference (only after reviewing!)
```

## Structure

| Path | Content |
|---|---|
| `src/detector.py` | The vision part: rectification, grid, edges, stones, placement |
| `src/main.py` | CLI, SGF writer and debug images |
| `src/watcher.py` | Watches `capturas/` and processes whatever lands there |
| `capturas/` | Input inbox (`procesado/` and `fallidas/` after the watcher runs) |
| `sgf_output/` | Generated SGF files |
| `debug/<image>/` | Every intermediate step; `06_overlay.png` and `07_board.png` are the ones to check at a glance |
| `tests/muestras/` | Versioned reference corpus (13 hand-checked screenshots), separate from the inbox |

## Limitations

- If the screenshot cuts off both the wooden margin and the edge of the board, there is nothing to anchor the position to, so it gives a warning.
- It assumes 19×19 (all the problems in the app are).
- It's tuned for one specific app, with its colours and drawing style.

