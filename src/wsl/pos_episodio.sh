#!/usr/bin/env bash
# Pós-processa UM diretório de execução do gga.runner (um episódio de todos os jogos)
# e o move para o destino final. O harness sempre grava vídeo na resolução do
# viewport e strips de quadros, e isso não é configurável sem editar o harness.
#   - apaga frames/*_strip.jpg (os 4 quadros lado a lado; o OCR usa frames/NNNN.jpg);
#   - manter_video=1: reduz cada vídeo para 360 px de altura (VP8, 250 kbit/s),
#     como video/baixa_360p.webm, e apaga o original; manter_video=0: apaga o vídeo;
#   - copia para <destino> e remove a origem.
# Usa o ffmpeg que vem com o Playwright (~/.cache/gga-browsers/ffmpeg-1011).
# Obs.: o campo "video" de episode.json continua apontando para o original.
#
# Uso: bash src/wsl/pos_episodio.sh <origem> <destino> <manter_video:0|1>
set -uo pipefail

ORIGEM="${1:?origem}"
DESTINO="${2:?destino}"
MANTER_VIDEO="${3:?manter_video 0|1}"
FFMPEG="$HOME/.cache/gga-browsers/ffmpeg-1011/ffmpeg-linux"

find "$ORIGEM" -path '*/frames/*_strip.jpg' -delete
for original in "$ORIGEM"/*/video/page@*.webm; do
    [[ -f "$original" ]] || continue
    if [[ "$MANTER_VIDEO" == 1 ]]; then
        reduzido="$(dirname "$original")/baixa_360p.webm"
        if "$FFMPEG" -hide_banner -loglevel error -y -i "$original" \
                -vf scale=-2:360 -c:v libvpx -b:v 250k "$reduzido"; then
            rm -f "$original"
        else
            rm -f "$reduzido"
            echo "ERRO ao reduzir $original (mantido)"
        fi
    else
        rm -f "$original"
    fi
done
mkdir -p "$(dirname "$DESTINO")"
rm -rf "$DESTINO"
cp -r "$ORIGEM" "$DESTINO" && rm -rf "$ORIGEM"
echo "pós-processado: $DESTINO ($(du -sh "$DESTINO" | cut -f1))"
