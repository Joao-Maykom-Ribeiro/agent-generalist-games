#!/usr/bin/env bash
# Prepara o Ubuntu do WSL2 para rodar o gga.runner (o harness só roda em Linux).
#
# Etapas (idempotentes):
#   1. Pacotes do sistema (apt): Xvfb, python3-venv e libs/fontes do Chromium.
#      Precisa de sudo; pule com --sem-apt se já instalou.
#   2. venv Linux em ~/.venvs/gga (no disco do WSL, separado do .venv do Windows),
#      com as dependências do runner nas versões de requirements.txt.
#   3. Cópia do Chromium v1223 do kit (kit/browsers) para ~/.cache/gga-browsers,
#      o mesmo build usado no Kaggle, sem baixar nada. O kit não é alterado.
#
# Uso, a partir da raiz do projeto dentro do WSL:
#   bash src/wsl/setup_wsl.sh            # tudo
#   bash src/wsl/setup_wsl.sh --sem-apt  # só venv + navegador
set -euo pipefail

RAIZ="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
KIT="$RAIZ/data/raw/generalist-gaming-agent"
VENV="$HOME/.venvs/gga"
BROWSERS="$HOME/.cache/gga-browsers"

if [[ "${1:-}" != "--sem-apt" ]]; then
    echo "==> [1/3] Pacotes do sistema (sudo)"
    sudo apt-get update
    sudo apt-get install -y \
        python3-venv python3-pip \
        xvfb xauth \
        libnss3 libnspr4 libasound2t64 libatk-bridge2.0-0t64 libatk1.0-0t64 \
        libatspi2.0-0t64 libcups2t64 libdrm2 libgbm1 libxcomposite1 libxdamage1 \
        libxfixes3 libxrandr2 libxkbcommon0 libpango-1.0-0 libcairo2 \
        libegl-mesa0 libgl1-mesa-dri \
        fonts-liberation fonts-freefont-ttf fonts-noto-color-emoji
else
    echo "==> [1/3] apt pulado (--sem-apt)"
fi

echo "==> [2/3] venv em $VENV"
if [[ ! -x "$VENV/bin/python" ]]; then
    python3 -m venv "$VENV"
fi
"$VENV/bin/python" -m pip install --upgrade pip
# Só o que o harness importa (fastapi, uvicorn, PIL, playwright) + numpy para o agente.
"$VENV/bin/python" -m pip install \
    "fastapi>=0.165" "uvicorn>=0.55" "playwright==1.60.0" "pillow>=13.0" "numpy>=1.26"

echo "==> [3/3] Chromium do kit -> $BROWSERS"
mkdir -p "$BROWSERS"
for d in chromium-1223 chromium_headless_shell-1223 ffmpeg-1011; do
    if [[ -d "$KIT/kit/browsers/$d" && ! -e "$BROWSERS/$d/INSTALLATION_COMPLETE" ]]; then
        rm -rf "${BROWSERS:?}/$d"
        cp -r "$KIT/kit/browsers/$d" "$BROWSERS/"
    fi
done
# drvfs (/mnt/c) não preserva permissões: garante os executáveis.
find "$BROWSERS" -type f \( -name chrome -o -name chrome_crashpad_handler -o -name chrome-wrapper \
    -o -name headless_shell -o -name 'ffmpeg*' -o -name chrome_sandbox \) -exec chmod +x {} +

echo "==> Verificação"
"$VENV/bin/python" --version
command -v xvfb-run
PLAYWRIGHT_BROWSERS_PATH="$BROWSERS" "$VENV/bin/python" - <<'EOF'
from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    b = p.chromium.launch(headless=True, args=["--no-sandbox"])
    print("Chromium OK:", b.version)
    b.close()
EOF
echo "Pronto. Rode jogos com: bash src/wsl/rodar_runner.sh --game off_line --agent random --minutes 1 --out data/interim/runs/teste"
