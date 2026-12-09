"""Leitura do placar por OCR nos quadros salvos pelo runner (``--frames``).

O dataset não traz os leitores de score do harness (``gga/readers`` foi retirado),
então o runner local sempre devolve ``score=None``. Este módulo estima a pontuação
de cada episódio lendo o placar que o próprio jogo desenha na tela.

Escopo: é uma ferramenta de MEDIÇÃO para os jogos públicos, não parte do agente.
Por isso tem uma configuração por jogo (onde fica o placar e como agregá-lo);
o agente continua proibido de depender de ``game_id``.

Requisitos: roda no venv do WSL (``~/.venvs/gga``: pillow, numpy) e chama o
binário ``tesseract`` (apt ``tesseract-ocr``) pela linha de comando, sem pytesseract.

Uso (WSL, na raiz do projeto):
    ~/.venvs/gga/bin/python src/ocr_placar.py data/interim/runs/baseline \
        --saida data/processed/baseline_ocr
gera ``leituras.csv`` (uma linha por quadro lido) e ``episodios.csv`` (uma linha
por agente/episódio/jogo, com a pontuação estimada e o score normalizado).
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image, ImageOps

RAIZ = Path(__file__).resolve().parents[1]
GAMES_JSON = RAIZ / "data" / "raw" / "generalist-gaming-agent" / "games.json"


@dataclass(frozen=True)
class Campo:
    """Uma região do quadro lida com uma chamada ao OCR, de onde saem um ou mais números.

    ``caixa`` é (esquerda, topo, direita, base) em FRAÇÕES da largura/altura do
    quadro, para não depender da resolução. ``padroes`` mapeia o nome de cada
    valor a uma regex com um grupo que captura o número no texto lido. Exija o
    rótulo na regex: sem ele, ruído do cenário pode virar dígito.
    """
    nome: str
    caixa: tuple[float, float, float, float]
    padroes: dict[str, str]
    lista_branca: str = "0123456789"
    texto_claro: bool = False       # True: texto claro em fundo escuro (inverte antes do OCR)
    escala: int = 3
    limiar: int | None = None       # binarização fixa (0-255, após inverter); None = Otsu
    # pós-correção opcional: recebe o recorte RGB e o texto do OCR; devolve o texto
    # corrigido, ou None para descartar a leitura
    corrigir: Callable[[Image.Image, str], str | None] | None = None


@dataclass(frozen=True)
class ConfigJogo:
    """Como medir um jogo: campos a ler, a pontuação de cada quadro e como agregar o episódio.

    ``agregar`` recebe [(elapsed_s, pontuacao_quadro)] em ordem de tempo, só dos
    quadros amostrados, e devolve a pontuação do episódio (padrão: maior valor lido,
    a agregação "max" do harness)."""
    campos: tuple[Campo, ...]
    pontuacao: Callable[[dict[str, float | None]], float | None]
    agregar: Callable[[list[tuple[float, float | None]]], float | None] = (
        lambda serie: max((v for _, v in serie if v is not None), default=None))
    passo_amostra: int = 5          # lê 1 a cada N passos do agente (N x 200 ms)
    metodo: str = "ocr_max"
    nota: str = ""


def maior_sequencia_s(serie: list[tuple[float, float | None]], tolerancia: int = 1,
                      limite_s: float = 600.0) -> float | None:
    """Duração (s inteiros de jogo) da maior sequência contínua de quadros com valor não nulo.

    Uma sequência tolera até ``tolerancia`` quadros amostrados seguidos sem leitura
    (OCR falho num quadro isolado); mais que isso encerra a sequência. A duração vai
    do primeiro ao último quadro lido da sequência, limitada a ``limite_s``.
    Devolve 0 se nenhum quadro teve leitura, None se a série é vazia."""
    if not serie:
        return None
    melhor, inicio, ultimo, falhas = 0.0, None, None, 0
    for tempo, valor in serie:
        if valor is not None:
            if inicio is None:
                inicio = tempo
            ultimo, falhas = tempo, 0
            melhor = max(melhor, ultimo - inicio)
        elif inicio is not None:
            falhas += 1
            if falhas > tolerancia:
                inicio, ultimo, falhas = None, None, 0
    return float(min(np.floor(melhor), limite_s))


def _maior(*nomes: str) -> Callable[[dict[str, float | None]], float | None]:
    """Pontuação do quadro = maior valor lido entre ``nomes`` (None se nenhum foi lido)."""
    return lambda v: max((v[n] for n in nomes if v.get(n) is not None), default=None)


def _pontuacao_blarglike(v: dict[str, float | None]) -> float | None:
    """Score lido só vale se for igual a andar x nutrientes lidos no mesmo quadro;
    o High Score (melhor partida anterior) vale se for >= score. Leituras que não
    batem são descartadas: o OCR perde o quadro, mas não inventa pontuação."""
    candidatos = []
    score, andar, nutrientes = v.get("score"), v.get("andar"), v.get("nutrientes")
    if score is not None and andar is not None and nutrientes is not None and score == andar * nutrientes:
        candidatos.append(score)
        alto = v.get("highscore")
        if alto is not None and alto >= score:
            candidatos.append(alto)
    return max(candidatos, default=None)


def segmentar_glifos(recorte: Image.Image, limiar: int = 170) -> list[tuple[int, int, int]]:
    """(x inicial, largura, altura) de cada glifo de texto claro, da esquerda para a direita.

    Glifos = faixas de colunas com tinta separadas por colunas vazias; a altura é a
    das linhas com tinta dentro da faixa. Vetorizado com numpy."""
    tinta = np.asarray(ImageOps.grayscale(recorte)) > limiar
    colunas = np.concatenate(([False], tinta.any(axis=0), [False]))
    bordas = np.flatnonzero(np.diff(colunas.astype(np.int8)))
    glifos = []
    for x0, x1 in zip(bordas[::2], bordas[1::2]):
        linhas = np.flatnonzero(tinta[:, x0:x1].any(axis=1))
        glifos.append((int(x0), int(x1 - x0), int(linhas[-1] - linhas[0] + 1)))
    return glifos


def primeiro_grupo(glifos: list[tuple[int, int, int]], folga: float = 0.8) -> list[tuple[int, int, int]]:
    """Glifos do primeiro grupo contíguo: para no primeiro espaço maior que
    ``folga`` x a altura do glifo anterior (descarta o que vem depois, como a mira)."""
    grupo = glifos[:1]
    for anterior, atual in zip(glifos, glifos[1:]):
        if atual[0] - (anterior[0] + anterior[1]) > folga * anterior[2]:
            break
        grupo.append(atual)
    return grupo


def _corrigir_dinheiro_asteroid(recorte: Image.Image, texto: str) -> str | None:
    """Corrige o OCR de "$ NNN" na fonte do asteroid_capitalist e valida a forma.

    O Tesseract lê o 7 dessa fonte como 1. Na fonte, os dígitos têm largura fixa
    (~0,76 da altura) e só o 1 é estreito (~0,35). A leitura só é aceita se houver
    exatamente um glifo de "$" seguido de um glifo por dígito, todos da mesma altura
    (±20 %); então cada dígito é 1 se o glifo for estreito e, se o OCR disse 1 num
    glifo largo, vira 7. Qualquer outra forma (nave ou asteroide no recorte) é descartada."""
    achado = re.search(r"[\$S5]\s*(\d+)", texto)
    glifos = primeiro_grupo(segmentar_glifos(recorte))
    if not achado or len(glifos) != len(achado.group(1)) + 1:
        return None
    alturas = np.array([h for _, _, h in glifos], dtype=float)
    if alturas.min() < 0.8 * np.median(alturas) or alturas.max() > 1.25 * np.median(alturas):
        return None
    largura_rel = np.array([w / h for _, w, h in glifos])
    if largura_rel[0] < 0.85:                     # o primeiro glifo tem de ser o "$", largo
        return None
    digitos = []
    for ch, rel in zip(achado.group(1), largura_rel[1:]):
        estreito = rel < 0.55
        if estreito:
            digitos.append("1")
        elif ch == "1":
            digitos.append("7")
        else:
            digitos.append(ch)
    return "$ " + "".join(digitos)


CONFIGS: dict[str, ConfigJogo] = {
    # Placar só aparece na tela de início/morte ("Score: N" e "Highscore: N").
    # Highscore é o melhor da sessão, que é a agregação "max" do harness.
    "off_line": ConfigJogo(
        campos=(
            Campo("score", (0.23, 0.365, 0.77, 0.425), {"score": r"^Score:\s*(\d+)$"},
                  "0123456789Score: "),
            Campo("highscore", (0.23, 0.418, 0.77, 0.478), {"highscore": r"^Highscore:\s*(\d+)$"},
                  "0123456789Highscore: "),
        ),
        pontuacao=_maior("score", "highscore"),
        nota="placar visível só no menu, após cada morte",
    ),
    # HUD de uma linha no topo, texto claro sobre preto:
    # "Battery: 49 / 50 | Nutrients: 1 | Floor: 1 | Score: 1 | High Score: 0".
    # Score = andar x nutrientes; High Score = melhor partida anterior da sessão.
    "blarglike": ConfigJogo(
        campos=(
            Campo("hud", (0.045, 0.004, 0.50, 0.032), {
                "bateria": r"Battery:\s*(\d+)",
                "nutrientes": r"Nutrients:\s*(\d+)",
                "andar": r"Floor:\s*(\d+)",
                "score": r"\|\s*Score:\s*(\d+)",
                "highscore": r"High\s*Score:\s*(\d+)",
            }, "0123456789BatteryNutrientsFloorScoreHigh:/| ", texto_claro=True),
        ),
        pontuacao=_pontuacao_blarglike,
        nota="HUD sempre visível no topo; score conferido contra andar x nutrientes",
    ),
    # Dinheiro no HUD durante o jogo ("$ 70", alto e perto do centro) e na tela de
    # fim de vida ("$ 220", abaixo de "CONGRATULATIONS, YOU EARNED"). Fonte
    # estilizada: o OCR é conferido e corrigido glifo a glifo (_corrigir_dinheiro_asteroid).
    # Configuração de pré-processamento escolhida por busca em grade nas amostras
    # (escala 2, limiar 210, psm 7: 4/5 acertos antes da correção do 7, 5/5 depois).
    "asteroid_capitalist": ConfigJogo(
        campos=(
            Campo("hud", (0.355, 0.008, 0.47, 0.036), {"dinheiro_hud": r"^\$ (\d+)$"},
                  "0123456789$S ", texto_claro=True, escala=2, limiar=45,
                  corrigir=_corrigir_dinheiro_asteroid),
            Campo("fim", (0.46, 0.34, 0.54, 0.375), {"dinheiro_fim": r"^\$ (\d+)$"},
                  "0123456789$S ", texto_claro=True, escala=2, limiar=45,
                  corrigir=_corrigir_dinheiro_asteroid),
        ),
        pontuacao=_maior("dinheiro_hud", "dinheiro_fim"),
        nota="HUD durante o jogo e total na tela de fim de vida; 7 corrigido pela largura do glifo",
    ),
    # A tela de batalha não mostra o tempo; o rodapé "Energy: 25 (+0.7)  Iron: 0
    # Stone: 6" só existe durante uma batalha. Pontuação = maior batalha contínua em
    # segundos de jogo (uma derrota recomeça a contagem). Limitações: uma vitória
    # (base mutante destruída) valeria 600 s e não é detectada; uma tela sobreposta
    # à batalha (ex.: opções) interrompe a contagem e subestima o tempo.
    "cavebots": ConfigJogo(
        campos=(
            Campo("rodape", (0.0, 0.915, 0.30, 0.985), {"energia": r"Energy:\s*(\d+)"},
                  "0123456789Energy:.()+ ", texto_claro=True),
        ),
        pontuacao=_maior("energia"),
        agregar=maior_sequencia_s,
        metodo="ocr_maior_batalha_s",
        nota="segundos da maior batalha contínua, pelo rodapé de recursos visível",
    ),
}


BORDA_PX = 20   # margem branca em volta do recorte: o Tesseract erra menos com texto longe da borda


def recortar(imagem: Image.Image, caixa: tuple[float, float, float, float]) -> Image.Image:
    """Recorta ``caixa`` (frações da largura/altura) de ``imagem``."""
    largura, altura = imagem.size
    esq, topo, dir_, base = caixa
    return imagem.crop((round(esq * largura), round(topo * altura),
                        round(dir_ * largura), round(base * altura)))


def preparar(recorte: Image.Image, campo: Campo) -> Image.Image:
    """Converte o recorte para cinza, amplia e binariza com texto preto em fundo branco.

    Com ``campo.limiar`` usa limiar fixo; sem ele, autocontraste + Otsu."""
    cinza = ImageOps.grayscale(recorte)
    if campo.texto_claro:
        cinza = ImageOps.invert(cinza)
    if campo.limiar is None:
        cinza = ImageOps.autocontrast(cinza)
    cinza = cinza.resize((cinza.width * campo.escala, cinza.height * campo.escala), Image.LANCZOS)
    pixels = np.asarray(cinza, dtype=np.uint8)
    limiar = campo.limiar if campo.limiar is not None else _otsu(pixels)
    binaria = Image.fromarray(np.where(pixels > limiar, 255, 0).astype(np.uint8))
    return ImageOps.expand(binaria, border=BORDA_PX, fill=255)


def _otsu(pixels: np.ndarray) -> int:
    """Limiar de Otsu de uma imagem em tons de cinza (0–255)."""
    hist = np.bincount(pixels.ravel(), minlength=256).astype(float)
    total = hist.sum()
    peso_fundo = np.cumsum(hist)
    soma = np.cumsum(hist * np.arange(256))
    peso_frente = total - peso_fundo
    with np.errstate(divide="ignore", invalid="ignore"):
        media_fundo = soma / peso_fundo
        media_frente = (soma[-1] - soma) / peso_frente
        variancia = peso_fundo * peso_frente * (media_fundo - media_frente) ** 2
    variancia = np.nan_to_num(variancia)
    return int(np.argmax(variancia))


def tesseract(imagem: Image.Image, lista_branca: str, psm: int = 7) -> str:
    """Roda o binário tesseract numa imagem (uma linha de texto, psm 7) e devolve o texto."""
    buffer = BytesIO()
    imagem.save(buffer, format="PNG")
    resultado = subprocess.run(
        ["tesseract", "stdin", "stdout", "--psm", str(psm),
         "-c", f"tessedit_char_whitelist={lista_branca}"],
        input=buffer.getvalue(), capture_output=True, check=True)
    return resultado.stdout.decode("utf-8", "replace").strip()


def ler_campo(imagem: Image.Image, campo: Campo) -> tuple[str, dict[str, float | None]]:
    """Texto de um campo (já pós-corrigido) e os números extraídos por cada regex (None se não casar)."""
    recorte = recortar(imagem, campo.caixa)
    texto = tesseract(preparar(recorte, campo), campo.lista_branca)
    if campo.corrigir is not None:
        corrigido = campo.corrigir(recorte, texto)
        texto = f"{texto} -> {corrigido}" if corrigido is not None else f"{texto} -> descartado"
        texto_regex = corrigido or ""
    else:
        texto_regex = texto
    valores = {}
    for nome, padrao in campo.padroes.items():
        achado = re.search(padrao, texto_regex)
        valores[nome] = float(achado.group(1)) if achado else None
    return texto, valores


def ler_quadro(caminho: Path, config: ConfigJogo) -> dict[str, object]:
    """Lê todos os campos de um quadro e calcula a pontuação daquele quadro."""
    imagem = Image.open(caminho).convert("RGB")
    linha: dict[str, object] = {"quadro": caminho.name}
    valores: dict[str, float | None] = {}
    for campo in config.campos:
        texto, lidos = ler_campo(imagem, campo)
        linha[f"{campo.nome}_texto"] = texto
        linha.update(lidos)
        valores.update(lidos)
    linha["pontuacao_quadro"] = config.pontuacao(valores)
    return linha


def quadros_amostrados(dir_jogo: Path, passo: int) -> list[Path]:
    """Quadros frames/NNNN.jpg a cada ``passo`` passos, sempre incluindo o último e o final.jpg."""
    quadros = sorted((dir_jogo / "frames").glob("[0-9][0-9][0-9][0-9].jpg"))
    escolhidos = quadros[::passo]
    if quadros and quadros[-1] not in escolhidos:
        escolhidos.append(quadros[-1])
    final = dir_jogo / "final.jpg"
    if final.exists():
        escolhidos.append(final)
    return escolhidos


def tempos_dos_passos(dir_jogo: Path) -> dict[str, float]:
    """{"NNNN": elapsed_s} a partir de steps.jsonl (o quadro frames/NNNN.jpg é o do passo N)."""
    tempos: dict[str, float] = {}
    caminho = dir_jogo / "steps.jsonl"
    if caminho.exists():
        with caminho.open(encoding="utf-8") as arquivo:
            for linha in arquivo:
                registro = json.loads(linha)
                if registro.get("step") is not None and registro.get("elapsed_s") is not None:
                    tempos[f"{int(registro['step']):04d}"] = float(registro["elapsed_s"])
    return tempos


def normalizar(valor: float | None, regra: dict) -> float | None:
    """(valor - floor) / (reference - floor), limitado a [0, 1], como gga/scoring.py para 'maximize'."""
    if valor is None:
        return None
    piso = float(regra.get("floor", 0))
    referencia = float(regra["reference"])
    return float(np.clip((valor - piso) / (referencia - piso), 0.0, 1.0))


def medir(base: Path, saida: Path) -> None:
    """Percorre base/<agente>/ep<k>/<jogo>/ e grava leituras.csv e episodios.csv em ``saida``.

    Retomável: cada célula (agente, episódio, jogo) concluída fica em ``saida/celulas/*.json``
    e é reaproveitada numa nova execução (apague a pasta para refazer tudo).
    """
    regras = {jogo: dados["scoring"] for jogo, dados in json.loads(GAMES_JSON.read_text())["games"].items()}
    saida.mkdir(parents=True, exist_ok=True)
    cache = saida / "celulas"
    cache.mkdir(exist_ok=True)
    leituras: list[dict[str, object]] = []
    episodios: list[dict[str, object]] = []
    for dir_jogo in sorted(base.glob("*/ep*/*/")):
        jogo = dir_jogo.name
        if not (dir_jogo / "episode.json").exists():
            continue
        agente, episodio = dir_jogo.parent.parent.name, dir_jogo.parent.name
        arquivo_celula = cache / f"{agente}__{episodio}__{jogo}.json"
        if arquivo_celula.exists():
            celula = json.loads(arquivo_celula.read_text(encoding="utf-8"))
            leituras.extend(celula["leituras"])
            episodios.append(celula["episodio"])
            print(f"{agente}/{episodio}/{jogo}: já medido (cache)", flush=True)
            continue
        leituras_celula: list[dict[str, object]] = []
        meta = json.loads((dir_jogo / "episode.json").read_text())
        render = meta.get("render_stats") or {}
        linha_ep: dict[str, object] = {
            "agente": agente, "episodio": episodio, "jogo": jogo,
            "status": meta.get("status"), "passos": meta.get("steps"),
            "game_s": render.get("game_s"), "speed": render.get("speed"),
            "atrasados": (meta.get("cadence_stats") or {}).get("behind"),
            "pontuacao": None, "normalizado": None, "quadros_lidos": 0, "metodo": "sem_config",
        }
        config = CONFIGS.get(jogo)
        if config is not None:
            tempos = tempos_dos_passos(dir_jogo)
            serie: list[tuple[float, float | None]] = []
            for caminho in quadros_amostrados(dir_jogo, config.passo_amostra):
                tempo = tempos.get(caminho.stem, max(tempos.values(), default=0.0))
                linha = {"agente": agente, "episodio": episodio, "jogo": jogo, "elapsed_s": tempo,
                         **ler_quadro(caminho, config)}
                leituras_celula.append(linha)
                valor = linha["pontuacao_quadro"]
                serie.append((tempo, None if valor is None else float(valor)))
            serie.sort(key=lambda par: par[0])
            pontuacao = config.agregar(serie)
            linha_ep.update(pontuacao=pontuacao, normalizado=normalizar(pontuacao, regras[jogo]),
                            quadros_lidos=sum(v is not None for _, v in serie), metodo=config.metodo)
        leituras.extend(leituras_celula)
        episodios.append(linha_ep)
        temporario = arquivo_celula.with_suffix(".tmp")
        temporario.write_text(json.dumps({"episodio": linha_ep, "leituras": leituras_celula},
                                         ensure_ascii=False, default=str), encoding="utf-8")
        temporario.replace(arquivo_celula)
        print(f"{agente}/{episodio}/{jogo}: pontuacao={linha_ep['pontuacao']} "
              f"(quadros com leitura: {linha_ep['quadros_lidos']})", flush=True)
    _gravar_csv(saida / "leituras.csv", leituras)
    _gravar_csv(saida / "episodios.csv", episodios)


def _gravar_csv(caminho: Path, linhas: list[dict[str, object]]) -> None:
    """Grava uma lista de dicionários como CSV (colunas = união das chaves, em ordem de aparição)."""
    colunas: list[str] = []
    for linha in linhas:
        colunas.extend(k for k in linha if k not in colunas)
    with caminho.open("w", newline="", encoding="utf-8") as arquivo:
        escritor = csv.DictWriter(arquivo, fieldnames=colunas)
        escritor.writeheader()
        escritor.writerows(linhas)


def main() -> None:
    """CLI: ``ocr_placar.py <base> --saida <dir>`` ou ``ocr_placar.py --quadro <jpg> --jogo <id>``."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base", nargs="?", type=Path, help="diretório com <agente>/ep<k>/<jogo>/")
    ap.add_argument("--saida", type=Path, default=RAIZ / "data" / "processed" / "baseline_ocr")
    ap.add_argument("--quadro", type=Path, help="lê um único quadro (teste de recorte)")
    ap.add_argument("--jogo", help="id do jogo, com --quadro")
    args = ap.parse_args()
    if args.quadro:
        print(json.dumps(ler_quadro(args.quadro, CONFIGS[args.jogo]), ensure_ascii=False))
    elif args.base:
        medir(args.base, args.saida)
    else:
        ap.error("informe <base> ou --quadro")


if __name__ == "__main__":
    main()
