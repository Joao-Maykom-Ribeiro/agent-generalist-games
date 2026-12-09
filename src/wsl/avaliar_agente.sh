#!/usr/bin/env bash
# Avalia UM agente com o mesmo protocolo do baseline (src/wsl/baseline.sh), para comparação
# direta: os 4 jogos públicos, N episódios de M min, GPU d3d12 headless, --frames para o
# OCR, --salt baseline-ep<k> no episódio k (o mesmo do baseline), vídeo reduzido no
# primeiro e no último episódio. Grava em data/interim/runs/avaliacao/<rotulo>/ep<k>.
# Retomável: um episódio cujo run.json no destino tem "finished" é pulado.
#
# Uso (do PowerShell, na raiz do projeto):
#   wsl -d Ubuntu --cd /mnt/c/projetos/ciencia-dados -- bash src/wsl/avaliar_agente.sh <rotulo> <agent.py> [episodios=3] [minutos=10]
set -uo pipefail

RAIZ="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$RAIZ"
ROTULO="${1:?rotulo do agente}"
AGENTE="${2:?caminho do agent.py}"
EPISODIOS="${3:-3}"
MINUTOS="${4:-10}"
SAIDA="data/interim/runs/avaliacao/$ROTULO"
TRABALHO="$HOME/gga-runs/avaliacao/$ROTULO"
mkdir -p "$SAIDA" "$TRABALHO"
exec > >(tee -a "$SAIDA.log") 2>&1      # log em data/interim/runs/avaliacao/<rotulo>.log

export GGA_HEADLESS=1 GALLIUM_DRIVER=d3d12
export LD_LIBRARY_PATH="/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

echo "$(date '+%F %T') avaliação $ROTULO ($AGENTE): $EPISODIOS episódios x $MINUTOS min, GPU d3d12 headless"
for ((ep = 1; ep <= EPISODIOS; ep++)); do
    manter_video=0
    [[ $ep == 1 || $ep == "$EPISODIOS" ]] && manter_video=1
    destino="$SAIDA/ep$ep"
    if [[ -f "$destino/run.json" ]] && grep -q '"finished"' "$destino/run.json"; then
        echo "$(date +%T) pulando $ROTULO ep$ep (já concluído)"
        continue
    fi
    temp="$TRABALHO/ep$ep"
    rm -rf "$temp"
    echo "$(date +%T) iniciando $ROTULO ep$ep"
    bash src/wsl/rodar_runner.sh --games all --agent "$AGENTE" \
        --minutes "$MINUTOS" --frames --salt "baseline-ep$ep" --out "$temp" \
        || echo "$(date +%T) AVISO: $ROTULO ep$ep terminou com status != 0"
    bash src/wsl/pos_episodio.sh "$temp" "$destino" "$manter_video"
done
echo "$(date '+%F %T') avaliação $ROTULO concluída"
