#!/usr/bin/env bash
# Fechamento de 2026-12-08 da fila v0.5: o WSL caiu no pós-processamento do ep3, depois
# de o episódio terminar (run.json com "finished" em ~/gga-runs). Relançar fila_v05.sh
# apagaria esse ep3 e o refaria; este script só conclui o que faltou:
#   1. pós-processa ~/gga-runs/avaliacao/agente_v0.5/ep3 (se ainda estiver lá);
#   2. roda o OCR das avaliações (retomável pelo cache de células).
# Uso: wsl -d Ubuntu --cd /mnt/c/projetos/ciencia-dados -- bash src/wsl/fechar_v05.sh
set -uo pipefail

RAIZ="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$RAIZ"
LOG="data/interim/runs/fila_v05.log"
exec > >(tee -a "$LOG") 2>&1

ORIGEM="$HOME/gga-runs/avaliacao/agente_v0.5/ep3"
DESTINO="data/interim/runs/avaliacao/agente_v0.5/ep3"
echo "$(date '+%F %T') fechamento v0.5: pós-processamento do ep3 + OCR"
if [[ -f "$ORIGEM/run.json" ]] && grep -q '"finished"' "$ORIGEM/run.json"; then
    # Sem reduzir vídeo: o WSL desligou 2x durante o ffmpeg do blarglike deste ep3.
    # Os vídeos originais são copiados como estão (o OCR só usa frames/NNNN.jpg).
    find "$ORIGEM" -path '*/frames/*_strip.jpg' -delete
    for parcial in "$ORIGEM"/*/video/baixa_360p.webm; do
        [[ -f "$parcial" ]] || continue
        ls "$(dirname "$parcial")"/page@*.webm >/dev/null 2>&1 && rm -f "$parcial"
    done
    mkdir -p "$(dirname "$DESTINO")"
    rm -rf "$DESTINO"
    cp -r "$ORIGEM" "$DESTINO" && rm -rf "$ORIGEM"
    echo "copiado sem reduzir vídeo: $DESTINO ($(du -sh "$DESTINO" | cut -f1))"
elif [[ -f "$DESTINO/run.json" ]]; then
    echo "ep3 já estava no destino"
else
    echo "ERRO: ep3 não encontrado concluído em $ORIGEM nem em $DESTINO"
    exit 1
fi

echo "$(date '+%F %T') OCR das avaliações"
bash src/wsl/ocr_placar.sh data/interim/runs/avaliacao --saida data/processed/avaliacao_ocr
echo "$(date '+%F %T') fila v0.5 concluída"
