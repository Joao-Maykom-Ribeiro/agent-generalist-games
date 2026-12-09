#!/usr/bin/env bash
# Baseline: cada agente de referência joga os 4 jogos públicos, N episódios de M min.
#
# - Renderização na GPU (Mesa d3d12 via WSL, headless do harness: GGA_HEADLESS=1).
#   Nesta máquina a CPU (llvmpipe/Xvfb) roda asteroid a ~0,5x; a GPU, a ~0,7x.
#   Jogos abaixo de 1,0x são cortados pelo limite de relógio do harness: o tempo
#   de jogo efetivo fica em render_stats.game_s de cada episode.json.
# - Episódios intercalados (ep1: template, aleatório; ep2: ...), para que um
#   baseline interrompido tenha os dois agentes com o mesmo número de episódios.
# - O episódio k usa --salt baseline-ep<k> para os dois agentes (comparação pareada).
# - --frames salva o que o agente viu a cada passo, para o OCR do placar. A execução
#   grava no disco nativo do WSL (~/gga-runs; /mnt/c é lento e atrasa o agente) e
#   pos_episodio.sh move o resultado para data/interim/runs/baseline/<agente>/ep<k>,
#   com vídeo reduzido a 360 px no primeiro e no último episódio e sem vídeo nos demais.
# - Retomável: um episódio cujo run.json no destino tem "finished" é pulado.
#
# Uso (do PowerShell, na raiz do projeto):
#   wsl -d Ubuntu --cd /mnt/c/projetos/ciencia-dados -- bash src/wsl/baseline.sh [episodios=3] [minutos=10]
set -uo pipefail

RAIZ="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$RAIZ"
EPISODIOS="${1:-3}"
MINUTOS="${2:-10}"
SAIDA="data/interim/runs/baseline"
TRABALHO="$HOME/gga-runs/baseline"
mkdir -p "$SAIDA" "$TRABALHO"
exec > >(tee -a "$SAIDA.log") 2>&1      # log em data/interim/runs/baseline.log

export GGA_HEADLESS=1 GALLIUM_DRIVER=d3d12
export LD_LIBRARY_PATH="/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

declare -A AGENTES=(
    [template]="data/raw/generalist-gaming-agent/submission/agent.py"
    [aleatorio]="src/agentes/aleatorio.py"
)
ORDEM=(template aleatorio)

echo "$(date '+%F %T') baseline: $EPISODIOS episódios x $MINUTOS min, GPU d3d12 headless"
for ((ep = 1; ep <= EPISODIOS; ep++)); do
    manter_video=0
    [[ $ep == 1 || $ep == "$EPISODIOS" ]] && manter_video=1
    for nome in "${ORDEM[@]}"; do
        destino="$SAIDA/$nome/ep$ep"
        if [[ -f "$destino/run.json" ]] && grep -q '"finished"' "$destino/run.json"; then
            echo "$(date +%T) pulando $nome ep$ep (já concluído)"
            continue
        fi
        temp="$TRABALHO/$nome/ep$ep"
        rm -rf "$temp"
        echo "$(date +%T) iniciando $nome ep$ep"
        bash src/wsl/rodar_runner.sh --games all --agent "${AGENTES[$nome]}" \
            --minutes "$MINUTOS" --frames --salt "baseline-ep$ep" --out "$temp" \
            || echo "$(date +%T) AVISO: $nome ep$ep terminou com status != 0"
        bash src/wsl/pos_episodio.sh "$temp" "$destino" "$manter_video"
    done
done
echo "$(date '+%F %T') baseline concluído"
