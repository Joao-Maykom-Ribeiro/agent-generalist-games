#!/usr/bin/env bash
# Para um baseline ou avaliação em andamento: SIGTERM nos laços (baseline.sh,
# avaliar_agente.sh, fila_v0*.sh), no OCR e no gga.runner, que
# encerra o jogo atual com status "interrupted" e fecha Chromium/Xvfb.
# Usa pgrep com o padrão exato e exclui o próprio processo (um `pkill -f` no
# `bash -c` que o chamou mataria o chamador).
#
# Uso (do PowerShell, na raiz do projeto):
#   wsl -d Ubuntu --cd /mnt/c/projetos/ciencia-dados -- bash src/wsl/parar_baseline.sh
set -uo pipefail

LACOS='src/wsl/(baseline|avaliar_agente|fila_v0[0-9]+)\.sh|src/ocr_placar\.py'
alvos=$(pgrep -f "$LACOS|-m gga\.runner" | grep -vx "$$" || true)
if [[ -z "$alvos" ]]; then
    echo "nada rodando"
    exit 0
fi
echo "parando: $(echo $alvos)"
kill -TERM $alvos 2>/dev/null || true
for _ in $(seq 30); do
    sleep 1
    restantes=$(pgrep -f "$LACOS|-m gga\.(runner|gateway)|chrome-linux64/chrome" || true)
    [[ -z "$restantes" ]] && { echo "parado"; exit 0; }
done
echo "ainda rodando após 30 s: $(echo $restantes)"
exit 1
