#!/usr/bin/env bash
# Roda o gga.runner no WSL com o venv e o Chromium preparados por setup_wsl.sh.
# Todos os argumentos vão para `python -m gga.runner`; os caminhos de --out e
# --agent são convertidos em absolutos, porque o gateway do harness roda com
# cwd dentro do kit e gravaria o vídeo em data/raw/ se recebesse um caminho relativo.
#
# Exemplo (do PowerShell, na raiz do projeto):
#   wsl -d Ubuntu -- bash src/wsl/rodar_runner.sh --game off_line --agent src/agent.py --minutes 1 --out data/interim/runs/teste
set -euo pipefail

RAIZ="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$RAIZ"

absoluto() {
    # Caminho absoluto em relação à raiz do projeto; nomes sem "/" nem ".py" (ex.: random) ficam como estão.
    case "$1" in
        /*) echo "$1" ;;
        */*|*.py) echo "$RAIZ/$1" ;;
        *) echo "$1" ;;
    esac
}

args=()
while (($#)); do
    case "$1" in
        --out|--agent)
            args+=("$1" "$(absoluto "$2")"); shift 2 ;;
        --out=*|--agent=*)
            args+=("${1%%=*}=$(absoluto "${1#*=}")"); shift ;;
        *)
            args+=("$1"); shift ;;
    esac
done

export PYTHONPATH="$RAIZ/data/raw/generalist-gaming-agent${PYTHONPATH:+:$PYTHONPATH}"
export PLAYWRIGHT_BROWSERS_PATH="${PLAYWRIGHT_BROWSERS_PATH:-$HOME/.cache/gga-browsers}"
exec "$HOME/.venvs/gga/bin/python" -m gga.runner "${args[@]}"
