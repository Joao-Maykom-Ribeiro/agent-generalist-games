#!/usr/bin/env bash
# Roda UMA partida com o navegador visível na tela do Windows (WSLg), para
# inspeção visual. Usa `python -m gga.game` (modo em processo do harness), que,
# ao contrário do gga.runner, não força o Xvfb: o Chromium abre no DISPLAY do WSLg.
# Não grava steps.jsonl nem frames; só o vídeo (em --video-dir) e a linha de resultado.
#
# Uso (do PowerShell, na raiz do projeto):
#   wsl -d Ubuntu -- bash src/wsl/rodar_visivel.sh <jogo> <agent.py> [minutos] [dir_video]
# Exemplo:
#   wsl -d Ubuntu -- bash src/wsl/rodar_visivel.sh asteroid_capitalist src/agentes/aleatorio.py 2
set -euo pipefail

RAIZ="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$RAIZ"

JOGO="${1:?informe o jogo (id do games.json)}"
AGENTE="${2:?informe o caminho do agent.py}"
MINUTOS="${3:-2}"
VIDEO="${4:-data/interim/runs/visivel/${JOGO}_$(date +%Y%m%d_%H%M%S)}"
[[ "$AGENTE" = /* ]] || AGENTE="$RAIZ/$AGENTE"
[[ "$VIDEO" = /* ]] || VIDEO="$RAIZ/$VIDEO"
mkdir -p "$VIDEO"

export DISPLAY="${DISPLAY:-:0}"           # WSLg
unset GGA_HEADLESS
export PYTHONPATH="$RAIZ/data/raw/generalist-gaming-agent${PYTHONPATH:+:$PYTHONPATH}"
export PLAYWRIGHT_BROWSERS_PATH="${PLAYWRIGHT_BROWSERS_PATH:-$HOME/.cache/gga-browsers}"
cd "$RAIZ/data/raw/generalist-gaming-agent"   # mesmo cwd que o runner usa para o gateway
exec "$HOME/.venvs/gga/bin/python" -m gga.game --game "$JOGO" --agent "$AGENTE" \
    --minutes "$MINUTOS" --video-dir "$VIDEO"
