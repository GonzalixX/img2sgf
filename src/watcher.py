"""Vigila la carpeta capturas/ y convierte a SGF cada imagen nueva.

    uv run src/watcher.py            # vigila y procesa
    uv run src/watcher.py --katrain  # ademas abre cada SGF en KaTrain

Las imagenes procesadas con exito se mueven a capturas/procesado/; las que
fallan van a capturas/fallidas/ (con su carpeta de debug para revisarlas).
"""

import os
import shutil
import sys
import time

from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import main as M  # noqa: E402

EXTS = (".jpg", ".jpeg", ".png")
DONE_DIR = os.path.join(M.CAPTURAS_DIR, "procesado")
FAIL_DIR = os.path.join(M.CAPTURAS_DIR, "fallidas")


def _stable(path, tries=12, delay=0.25):
    """Espera a que el fichero termine de escribirse."""
    last = -1
    for _ in range(tries):
        try:
            size = os.path.getsize(path)
        except OSError:
            return False
        if size == last and size > 0:
            return True
        last = size
        time.sleep(delay)
    return last > 0


def _move(path, dest_dir):
    os.makedirs(dest_dir, exist_ok=True)
    base = os.path.basename(path)
    dest = os.path.join(dest_dir, base)
    n = 1
    while os.path.exists(dest):
        stem, ext = os.path.splitext(base)
        dest = os.path.join(dest_dir, f"{stem}_{n}{ext}")
        n += 1
    try:
        shutil.move(path, dest)
    except OSError as e:
        print(f"[WARN] no se pudo mover {base}: {e}")
    return dest


def handle(path, open_katrain=False):
    if not path.lower().endswith(EXTS):
        return
    if not os.path.isfile(path) or not _stable(path):
        return
    name = os.path.basename(path)
    print("=" * 72)
    print(f"[NUEVA] {name}")
    try:
        r = M.process_image(path)
    except Exception as e:                      # noqa: BLE001 - el vigilante no debe morir
        print(f"[ERROR] {name}: excepcion inesperada: {e}")
        r = None
    if r:
        _move(path, DONE_DIR)
        if open_katrain:
            M.open_in_katrain(r["sgf"])
    else:
        _move(path, FAIL_DIR)
        print(f"[AVISO] {name} movida a capturas/fallidas (mira debug/{os.path.splitext(name)[0]})")


class Handler(FileSystemEventHandler):
    def __init__(self, open_katrain):
        self.open_katrain = open_katrain

    def on_created(self, event):
        if not event.is_directory:
            handle(event.src_path, self.open_katrain)

    def on_moved(self, event):
        if not event.is_directory:
            handle(event.dest_path, self.open_katrain)


def main():
    open_katrain = "--katrain" in sys.argv
    os.makedirs(M.CAPTURAS_DIR, exist_ok=True)
    # procesa lo que ya hubiera en la carpeta
    for f in sorted(os.listdir(M.CAPTURAS_DIR)):
        handle(os.path.join(M.CAPTURAS_DIR, f), open_katrain)

    obs = Observer()
    obs.schedule(Handler(open_katrain), M.CAPTURAS_DIR, recursive=False)
    obs.start()
    print("=" * 72)
    print(f"Vigilando {M.CAPTURAS_DIR}")
    print("Deja ahi las capturas del movil; los SGF apareceran en sgf_output/.")
    print("Ctrl+C para salir.")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nSaliendo...")
    finally:
        obs.stop()
        obs.join()


if __name__ == "__main__":
    main()
