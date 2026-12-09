#!/usr/bin/env bash
# Fila de 2026-12-06: avalia o agente v0.4 com o mesmo protocolo do baseline, v0.2 e v0.3
# (4 jogos, 3 episódios x 10 min, salts baseline-ep<k>) e depois roda o OCR do placar.
# O agente avaliado é uma cópia congelada de src/agent.py
# (data/interim/runs/avaliacao/agent_v0.4.py), registrada com sha256 no log.
# Retomável: episódios concluídos são pulados e o OCR reaproveita o cache de células.
#
# Uso (do PowerShell, na raiz do projeto):
#   wsl -d Ubuntu --cd /mnt/c/projetos/ciencia-dados -- bash src/wsl/fila_v04.sh
# Para interromper: src/wsl/parar_baseline.sh.
set -uo pipefail

RAIZ="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$RAIZ"
AGENTE="data/interim/runs/avaliacao/agent_v0.4.py"
LOG="data/interim/runs/fila_v04.log"
exec > >(tee -a "$LOG") 2>&1

echo "$(date '+%F %T') fila v0.4: avaliando $AGENTE ($(sha256sum "$AGENTE" | cut -c1-16))"
bash src/wsl/avaliar_agente.sh agente_v0.4 "$AGENTE" 3 10

echo "$(date '+%F %T') OCR das avaliações"
bash src/wsl/ocr_placar.sh data/interim/runs/avaliacao --saida data/processed/avaliacao_ocr
echo "$(date '+%F %T') fila v0.4 concluída"
