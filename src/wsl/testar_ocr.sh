#!/usr/bin/env bash
# Teste de regressão do OCR: lê as amostras rotuladas de data/interim/ocr_amostras
# e compara a pontuação do quadro com o valor esperado (rótulos verificados à mão).
#
# Uso (do PowerShell, na raiz do projeto):
#   wsl -d Ubuntu --cd /mnt/c/projetos/ciencia-dados -- bash src/wsl/testar_ocr.sh
set -uo pipefail
RAIZ="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$RAIZ"
exec nice -n 10 "$HOME/.venvs/gga/bin/python" - <<'EOF'
import sys
from pathlib import Path
sys.path.insert(0, "src")
from ocr_placar import CONFIGS, ler_quadro

A = Path("data/interim/ocr_amostras")
# (jogo, quadro, pontuação esperada do quadro; None = deve ser descartado)
CASOS = [
    ("off_line", Path("data/interim/runs/teste-wsl-template2/off_line/final.jpg"), 3),
    ("blarglike", A / "blarglike/0400.jpg", 1),
    ("blarglike", A / "blarglike/0010.jpg", None),     # transição cobre o HUD
    ("asteroid_capitalist", A / "asteroid_capitalist/0300.jpg", 140),
    ("asteroid_capitalist", A / "asteroid_capitalist/0600.jpg", 200),
    ("asteroid_capitalist", A / "asteroid_capitalist/0900.jpg", 70),
    ("asteroid_capitalist", A / "asteroid_capitalist/1200.jpg", 70),
    ("asteroid_capitalist", A / "asteroid_capitalist/1500.jpg", 220),
    ("asteroid_capitalist", A / "asteroid_capitalist/1800.jpg", 40),
    # cavebots: só importa se o rodapé de batalha foi detectado (valor = energia lida)
    ("cavebots", A / "cavebots_aleatorio/0050.jpg", None),   # créditos
    ("cavebots", A / "cavebots_aleatorio/0600.jpg", None),   # opções
    ("cavebots", A / "cavebots_aleatorio/1800.jpg", "batalha"),
    ("cavebots", A / "cavebots_aleatorio/2100.jpg", None),   # opções
]
falhas = 0
for jogo, quadro, esperado in CASOS:
    if not quadro.exists():
        print(f"AUSENTE {quadro}"); continue
    linha = ler_quadro(quadro, CONFIGS[jogo])
    obtido = linha["pontuacao_quadro"]
    if esperado == "batalha":
        ok = obtido is not None
    else:
        ok = (obtido is None and esperado is None) or (obtido is not None and esperado is not None and obtido == esperado)
    falhas += not ok
    textos = {k: v for k, v in linha.items() if k.endswith("_texto")}
    print(f"{'ok  ' if ok else 'FALHA'} {jogo:20s} {quadro.name}: esperado={esperado} obtido={obtido} {textos}")
print(f"{len(CASOS) - falhas}/{len(CASOS)} quadros corretos")

# agregação do cavebots: maior sequência contínua, tolerando 1 quadro sem leitura
from ocr_placar import maior_sequencia_s
serie = [(0, None), (1, 5), (2, 5), (3, None), (4, 5), (5, None), (6, None), (7, 5), (8, 5)]
assert maior_sequencia_s(serie) == 3, maior_sequencia_s(serie)        # 1..4 (falha isolada em 3)
assert maior_sequencia_s([(0, None), (1, None)]) == 0
assert maior_sequencia_s([]) is None
assert maior_sequencia_s([(0, 1), (700, 1)]) == 600                   # limitado a 600 s
print("maior_sequencia_s ok")
sys.exit(1 if falhas else 0)
EOF
