@echo off
cd /d "C:\Users\gonza\Documents\Proyectos\go\img2sgf"
echo Iniciando Vigilante de Go...
echo Deja las capturas en capturas\ y los SGF apareceran en sgf_output\
uv run src/watcher.py %*
pause
