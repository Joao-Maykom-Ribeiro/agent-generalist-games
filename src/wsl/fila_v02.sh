#!/usr/bin/env bash
# Fila de 2026-12-02: espera o baseline terminar, avalia o agente v0.2 com o mesmo protocolo
# e roda o OCR do placar em tudo (baseline e v0.2) só no fim, para o OCR não disputar
# CPU com os jogos. O agente avaliado é uma cópia congelada de src/agent.py feita ao
# enfileirar (data/interim/runs/avaliacao/agent_v0.2.py), registrada com sha256.
#
# Uso (do PowerShell, na raiz do projeto):
#   wsl -d Ubuntu --cd /mnt/c/projetos/ciencia-dados -- bash src/wsl/fila_v02.sh
# Para interromper: src/wsl/parar_baseline.sh (também para esta fila).
set -uo pipefail

RAIZ="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$RAIZ"
AGENTE="data/interim/runs/avaliacao/agent_v0.2.py"
LOG="data/interim/runs/fila_v02.log"
mkdir -p data/interim/runs/avaliacao
exec > >(tee -a "$LOG") 2>&1

echo "$(date '+%F %T') fila v0.2: esperando o baseline terminar"
while pgrep -f 'src/wsl/baseline\.sh' > /dev/null; do
    sleep 60
done
faltam=0
for agente in template aleatorio; do
    for ep in 1 2 3; do
        arquivo="data/interim/runs/baseline/$agente/ep$ep/run.json"
        if ! { [[ -f "$arquivo" ]] && grep -q '"finished"' "$arquivo"; }; then
            echo "baseline incompleto: $arquivo"
            faltam=1
        fi
    done
done
if ((faltam)); then
    echo "$(date '+%F %T') baseline não terminou (interrompido?): fila cancelada"
    exit 1
fi

echo "$(date '+%F %T') baseline completo; avaliando v0.2 ($(sha256sum "$AGENTE" | cut -c1-16))"
bash src/wsl/avaliar_agente.sh agente_v0.2 "$AGENTE" 3 10

echo "$(date '+%F %T') OCR do baseline"
bash src/wsl/ocr_placar.sh data/interim/runs/baseline --saida data/processed/baseline_ocr
echo "$(date '+%F %T') OCR da v0.2"
bash src/wsl/ocr_placar.sh data/interim/runs/avaliacao --saida data/processed/avaliacao_ocr
echo "$(date '+%F %T') fila v0.2 concluída"
