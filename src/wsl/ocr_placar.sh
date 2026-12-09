#!/usr/bin/env bash
# Roda src/ocr_placar.py no venv do WSL (onde estão pillow, numpy e o tesseract).
# Todos os argumentos vão para o script Python.
#
# Exemplos (do PowerShell, na raiz do projeto):
#   wsl -d Ubuntu --cd /mnt/c/projetos/ciencia-dados -- bash src/wsl/ocr_placar.sh data/interim/runs/baseline --saida data/processed/baseline_ocr
#   wsl -d Ubuntu --cd /mnt/c/projetos/ciencia-dados -- bash src/wsl/ocr_placar.sh --quadro <jpg> --jogo off_line
set -euo pipefail
RAIZ="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$RAIZ"
exec nice -n 10 "$HOME/.venvs/gga/bin/python" src/ocr_placar.py "$@"
