"""Agente generalista para o GGA (v0.5): heurístico, sem modelo.

v0.5: na política por cores, o avatar fica dentro do campo de jogo (moldura
lisa detectada) e evita terminar colado na borda; ficar parado conta como
ação para a regra de travamento; o rodízio da recuperação recomeça quando a
anterior funcionou.

v0.4: jogos em grade por turnos deixam o passeio aleatório: o agente descobre
o avatar e o tamanho da célula pela resposta às teclas, aprende paredes, chão
e saídas e vai pelo caminho mais curto até os itens (cores raras ou células
únicas). Sem avatar encontrado, volta ao passeio aleatório.

v0.3: tela que só repete quadros recentes conta como travada (fim de partida
animado); sem cliques direitos aleatórios quando eles movem o que precisa
sobreviver.

Ideia
-----
O agente não conhece o jogo. Ele lê ``obs.info["controls"]`` e
``obs.info["description"]`` (que sempre vêm; ``game_id``/``title``/``genre``
nunca são usados) e monta um *perfil*: teclas de movimento, teclas para
começar e recomeçar, teclas de ação, uso do mouse (mirar, segurar o botão
para atirar, clicar no mapa), se o jogo é por turnos e *objetivos de cor*
("stay on the green line", "collect blue", "avoid orange"). Com esse perfil
ele escolhe uma de quatro políticas de jogo:

``cores``       (teclas de movimento + objetivos de cor) separa a tela em
                objetos por cor, descobre o avatar acompanhando quem obedece
                às teclas (sondagem esquerda/direita de um quadro), estima a
                velocidade dos objetos e planeja, a cada ponto da grade, a
                tecla e a duração (em quadros) que mantêm o avatar sobre a
                cor a ficar, longe das cores a evitar e perto das a pegar;
``turnos``      um toque de tecla de movimento por vez, esperando o efeito;
                em grade: avatar achado pela resposta às teclas, paredes
                aprendidas pelas batidas e caminho mais curto até os itens
                (sem avatar: passeio aleatório mantendo a direção);
``tempo_real``  segura combinações de teclas de movimento; se o mouse mira,
                aponta para o que se mexe na tela e segura o botão de tiro;
``mouse``       jogos guiados pelo mouse (estratégia): cliques e
                passar-o-mouse + tecla de construção dentro da área de jogo.

Duas camadas genéricas ficam por cima da política:

* **menus**: um detector de botões (retângulos com borda, centralizados)
  clica no primeiro botão quando o perfil diz que o jogo começa com um
  clique, e troca de botão se o clique não mudar a tela;
* **travamento**: se a tela fica parada por alguns segundos apesar das
  ações (ou, na política ``cores``, o avatar some e a tela congela por 1 s),
  o agente tenta, em rodízio, as teclas de recomeçar/começar, o botão
  encontrado e o centro da tela (telas de fim de jogo).

Só depende de ``gga.protocol``, numpy e Pillow (os dois já são usados pelo
próprio harness) e da biblioteca padrão. Cada decisão decodifica o JPEG em
escala reduzida (``Image.draft``), então leva poucos milissegundos.
"""
from __future__ import annotations

import heapq
import io
import random
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from PIL import Image

from gga.protocol import Action, Observation, ToolSpec

VERSAO = "v0.5"
SEMENTE = 42
REINICIOS = ("reload", "relaunch")          # códigos de dropped: o jogo voltou ao início

SETAS = {"cima": "ArrowUp", "baixo": "ArrowDown", "esquerda": "ArrowLeft", "direita": "ArrowRight"}
WASD = {"cima": "w", "baixo": "s", "esquerda": "a", "direita": "d"}
OPOSTA = {"cima": "baixo", "baixo": "cima", "esquerda": "direita", "direita": "esquerda"}
NOMES_TECLAS = {"space": "Space", "spacebar": "Space", "enter": "Enter", "return": "Enter",
                "shift": "Shift", "tab": "Tab", "escape": "Escape", "esc": "Escape",
                "ctrl": "Control", "control": "Control"}
VERBOS_MOVIMENTO = ("move", "fly", "steer", "walk", "run", "step", "drive", "go ", "navigate",
                    "control", "jump", "turn", "rotate", "thrust", "dodge")

ESCALA_MUDANCA = 8          # fator de redução para medir mudança entre quadros
ESCALA_BOTOES = 4           # fator de redução para procurar botões
LIMIAR_PIXEL = 10           # diferença de cinza (0-255) que conta como pixel mudado
PIXELS_PARADO = 3           # até quantos pixels mudados a tela conta como parada
SEGUNDOS_TRAVADO = 3.0      # tela parada por esse tempo (com ações) = travado
MIN_ACOES_TRAVADO = 4
QUADROS_CICLO = 15          # quadros recentes comparados (~3 s): tela que só repete = parada


# ---------------------------------------------------------------------------
# Perfil do jogo a partir do texto
# ---------------------------------------------------------------------------
@dataclass
class Perfil:
    """O que o texto do jogo diz sobre os controles."""

    movimento: dict[str, str] = field(default_factory=dict)   # direção -> tecla
    camera: dict[str, str] = field(default_factory=dict)      # teclas que só rolam a câmera
    inicio: list[str] = field(default_factory=list)           # teclas para começar
    reinicio: list[str] = field(default_factory=list)         # teclas para recomeçar
    acao: list[str] = field(default_factory=list)             # teclas de ação/construção
    clique_inicio: bool = False      # um botão na tela começa o jogo (Play/OK/Start)
    mira: bool = False               # o mouse mira
    tiro_segurado: bool = False      # segurar o botão esquerdo atira
    mouse_jogo: bool = False         # o jogo é jogado com cliques no mapa
    clique_direito: bool = False
    turnos: bool = False             # um passo por tecla (jogo por turnos/grade)
    sobrevivencia: bool = False      # a pontuação é tempo de sobrevivência
    mover_arriscado: bool = False    # clique direito move algo, e a pontuação é sobreviver
    cores: dict[str, list[str]] = field(default_factory=dict)  # ficar/pegar/evitar -> cores
    politica: str = "tempo_real"

    def resumo(self) -> dict[str, Any]:
        """Versão compacta para log."""
        return {"politica": self.politica, "mov": sorted(self.movimento.values()), "cores": self.cores,
                "inicio": self.inicio, "reinicio": self.reinicio, "acao": self.acao,
                "clique_inicio": self.clique_inicio, "mira": self.mira,
                "tiro_segurado": self.tiro_segurado, "mouse_jogo": self.mouse_jogo,
                "sobrevivencia": self.sobrevivencia, "mover_arriscado": self.mover_arriscado}


def _nome_tecla(palavra: str) -> str | None:
    """Converte uma palavra do texto ('space', "'R'", 'enter') num nome de tecla do harness."""
    p = palavra.strip(" '\"`.,!:;()").lower()
    if p in NOMES_TECLAS:
        return NOMES_TECLAS[p]
    if len(p) == 1 and (p.isalnum()):
        return p
    return None


def _sentencas(texto: str) -> list[str]:
    """Divide o texto em frases, em minúsculas (aspas e '==' não quebram frase)."""
    return [s.strip() for s in re.split(r"(?<=[.;!?])\s+", texto.lower()) if s.strip()]


def interpretar_controles(descricao: str, controles: str) -> Perfil:
    """Monta o :class:`Perfil` a partir da descrição e dos controles do jogo.

    É uma leitura por palavras-chave, pensada para o estilo dos textos da
    competição ("Press Space to start", "use the arrow keys to steer",
    "hold the left mouse button to fire", "press Q, W, E or R to build").
    """
    perfil = Perfil()
    texto = f"{controles} {descricao}".lower()
    for frase in _sentencas(controles):
        mov = any(v in frase for v in VERBOS_MOVIMENTO)
        tem_setas = "arrow" in frase
        tem_wasd = "wasd" in frase
        if tem_setas or tem_wasd:
            teclas = SETAS if tem_setas else WASD
            if "scroll" in frase and not mov:
                perfil.camera.update(teclas)
            elif not perfil.movimento:
                perfil.movimento.update(teclas)
        # "press X to start/begin", "press 'R' to restart / play again"
        for m in re.finditer(r"press\s+(?:the\s+)?(['\"]?[\w]+['\"]?)\s+(?:key\s+)?to\s+(\w+(?:\s+\w+)?)", frase):
            tecla, objetivo = _nome_tecla(m.group(1)), m.group(2)
            if tecla is None:
                continue
            if objetivo.startswith(("restart", "play again", "retry", "try again", "reset")):
                perfil.reinicio.append(tecla)
            elif objetivo.startswith(("start", "begin", "play", "launch", "continue")):
                perfil.inicio.append(tecla)
            else:
                perfil.acao.append(tecla)
        if "press any key" in frase or "any key to" in frase:
            perfil.inicio.append("Space")
        if "again after" in frase and perfil.inicio:
            perfil.reinicio.extend(perfil.inicio)
        # listas de letras: "press Q, W, E or R to build"
        m = re.search(r"press\s+((?:[a-z0-9],\s*)+[a-z0-9],?\s+(?:or|and)\s+[a-z0-9])\b", frase)
        if m:
            perfil.acao.extend(re.findall(r"\b([a-z0-9])\b", m.group(1)))
        if re.search(r"click\s+(?:the\s+)?['\"]?(play|start|ok|continue|begin|new game)", frase) \
                or re.search(r"click\s+(?:on\s+)?(?:a\s+|the\s+)?button", frase):
            perfil.clique_inicio = True
        if re.search(r"\b(?:left-click|left click|click)\s+(?:a|an|on|the)\s+(?!button)\w+", frase) \
                and not re.search(r"click\s+(?:the\s+)?['\"]?(play|start|ok|continue|begin)", frase):
            perfil.mouse_jogo = True
        if "right-click" in frase or "right click" in frase:
            perfil.mouse_jogo = perfil.clique_direito = True
        if "aim" in frase or "move the mouse" in frase:
            perfil.mira = True
        if re.search(r"hold\s+(?:down\s+)?the\s+(?:left\s+)?mouse", frase) and \
                any(p in frase for p in ("fire", "shoot", "attack")):
            perfil.tiro_segurado = True
        if "hover" in frase:
            perfil.mouse_jogo = True
    if "turn-based" in texto or "per press" in texto or "grid step" in texto:
        perfil.turnos = True
    perfil.sobrevivencia = any(re.search(r"score\b[^.]*\bsurviv", s) for s in _sentencas(descricao))
    perfil.mover_arriscado = perfil.sobrevivencia and bool(
        re.search(r"right[- ]click\s+(?:to\s+)?(?:move|moves|relocate)", texto))
    # sem duplicatas, sem teclas de movimento/reinício entre as de ação
    usadas = set(perfil.movimento.values()) | set(perfil.camera.values())
    perfil.inicio = list(dict.fromkeys(perfil.inicio))
    perfil.reinicio = list(dict.fromkeys(perfil.reinicio))
    perfil.acao = [t for t in dict.fromkeys(perfil.acao)
                   if t not in usadas and t not in perfil.reinicio and t not in perfil.inicio]
    perfil.cores = {k: v for k, v in objetivos_de_cor(f"{descricao}. {controles}").items() if v}
    if perfil.turnos and perfil.movimento:
        perfil.politica = "turnos"
    elif perfil.movimento and perfil.cores and not perfil.tiro_segurado:
        perfil.politica = "cores"
    elif perfil.movimento:
        perfil.politica = "tempo_real"
    elif perfil.mouse_jogo or perfil.mira:
        perfil.politica = "mouse"
    else:                                  # texto sem pistas: setas + Space + cliques
        perfil.movimento = dict(SETAS)
        perfil.acao = perfil.acao or ["Space"]
        perfil.mouse_jogo = True
        perfil.politica = "tempo_real"
    return perfil


# ---------------------------------------------------------------------------
# Visão: decodificação reduzida, mudança entre quadros e botões
# ---------------------------------------------------------------------------
def decodificar_cinza(jpeg: bytes, fator: int) -> np.ndarray:
    """Decodifica o JPEG em tons de cinza reduzido ~``fator`` vezes (rápido: usa a DCT reduzida)."""
    imagem = Image.open(io.BytesIO(jpeg))
    largura, altura = imagem.size
    imagem.draft("L", (max(1, largura // fator), max(1, altura // fator)))
    return np.asarray(imagem.convert("L"), dtype=np.int16)


def pixels_mudados(a: np.ndarray, b: np.ndarray) -> int:
    """Quantos pixels mudaram mais que ``LIMIAR_PIXEL`` entre dois quadros reduzidos."""
    if a.shape != b.shape:
        return a.size
    return int(np.count_nonzero(np.abs(a - b) > LIMIAR_PIXEL))


def _corridas_horizontais(mascara: np.ndarray, comprimento_min: int) -> np.ndarray:
    """Trechos horizontais contínuos de ``mascara`` com ao menos ``comprimento_min`` pixels.

    Devolve um array (n, 3) com (linha, x inicial, x final exclusivo).
    """
    altura = mascara.shape[0]
    borda = np.zeros((altura, 1), dtype=np.int8)
    m = np.concatenate([borda, mascara.astype(np.int8), borda], axis=1)
    linhas_ini, x_ini = np.nonzero(np.diff(m, axis=1) == 1)
    _, x_fim = np.nonzero(np.diff(m, axis=1) == -1)      # mesma ordem (linha a linha)
    longos = (x_fim - x_ini) >= comprimento_min
    return np.stack([linhas_ini[longos], x_ini[longos], x_fim[longos]], axis=1)


def detectar_botoes(cinza: np.ndarray, fator: int = ESCALA_BOTOES,
                    max_corridas: int = 400) -> list[tuple[int, int, int, int]]:
    """Procura botões: retângulos com bordas horizontais e verticais nítidas.

    ``cinza`` é o quadro reduzido ``fator`` vezes. Devolve (cx, cy, largura,
    altura) em pixels do viewport, de cima para baixo.
    """
    altura, largura = cinza.shape
    borda_h = np.abs(np.diff(cinza, axis=0)) > 18
    borda_v = np.abs(np.diff(cinza, axis=1)) > 18
    corridas = _corridas_horizontais(borda_h, max(8, int(0.08 * largura)))
    if len(corridas) == 0:
        return []
    corridas = corridas[(corridas[:, 2] - corridas[:, 1]) <= 0.8 * largura][:max_corridas]
    candidatos = []
    for i in range(len(corridas)):
        ya, a0, a1 = corridas[i]
        resto = corridas[i + 1:]
        dy = resto[:, 0] - ya
        ok = ((dy >= 0.03 * altura) & (dy <= 0.2 * altura)
              & (np.abs(resto[:, 1] - a0) <= 3) & (np.abs(resto[:, 2] - a1) <= 3))
        for yb, b0, b1 in resto[ok]:
            x0, x1 = max(a0, b0), min(a1, b1)
            esquerda = borda_v[ya:yb, max(0, x0 - 2):x0 + 2].any(axis=1).mean()
            direita = borda_v[ya:yb, max(0, x1 - 3):min(largura - 1, x1 + 1)].any(axis=1).mean()
            if min(esquerda, direita) < 0.6:
                continue
            # uma borda longa no meio indica dois botões empilhados, não um
            meio = corridas[(corridas[:, 0] > ya + 2) & (corridas[:, 0] < yb - 2)]
            sobrepoe = np.minimum(meio[:, 2], x1) - np.maximum(meio[:, 1], x0)
            if np.any(sobrepoe > 0.6 * (x1 - x0)):
                continue
            candidatos.append((int(ya), int(yb), int(x0), int(x1)))
            break                         # o par mais próximo basta para esta borda de cima
    finais: list[tuple[int, int, int, int]] = []
    for c in sorted(candidatos):
        if any(abs(c[0] - f[0]) <= 4 and abs(c[2] - f[2]) <= 4 for f in finais):
            continue                      # borda dupla do mesmo botão
        finais.append(c)
    return [((x0 + x1) * fator // 2, (ya + yb) * fator // 2, (x1 - x0) * fator, (yb - ya) * fator)
            for ya, yb, x0, x1 in finais]


def botoes_de_menu(cinza: np.ndarray, largura: int, altura: int) -> list[tuple[int, int, int, int]]:
    """Botões com cara de menu: centralizados na horizontal e de tamanho médio."""
    return [b for b in detectar_botoes(cinza)
            if abs(b[0] - largura / 2) < 0.12 * largura and 0.06 * largura <= b[2] <= 0.7 * largura]


def alvo_em_movimento(atual: np.ndarray, anterior: np.ndarray | None, rng: random.Random,
                      margem: float = 0.05) -> tuple[float, float] | None:
    """Um ponto (fração da largura, fração da altura) onde a tela mudou, longe das bordas."""
    if anterior is None or anterior.shape != atual.shape:
        return None
    altura, largura = atual.shape
    ys, xs = np.nonzero(np.abs(atual - anterior) > 3 * LIMIAR_PIXEL)
    dentro = ((xs > margem * largura) & (xs < (1 - margem) * largura)
              & (ys > margem * altura) & (ys < (1 - margem) * altura))
    if not np.any(dentro):
        return None
    i = rng.randrange(int(np.count_nonzero(dentro)))
    return float(xs[dentro][i]) / largura, float(ys[dentro][i]) / altura


# ---------------------------------------------------------------------------
# Objetivos por cor ("stay on the green line", "collect blue", "avoid orange")
# ---------------------------------------------------------------------------
FAIXAS_MATIZ: dict[str, tuple[tuple[int, int], ...]] = {       # graus de matiz
    "red": ((345, 361), (0, 15)), "orange": ((15, 45),), "yellow": ((45, 70),),
    "green": ((70, 165),), "cyan": ((165, 195),), "blue": ((195, 255),),
    "purple": ((255, 290),), "pink": ((290, 345),),
}
CLASSES_COR = list(FAIXAS_MATIZ) + ["black", "white"]        # rótulo = índice + 1 (0: nenhuma)
SINONIMOS_COR = {"violet": "purple", "magenta": "pink", "lime": "green", "teal": "cyan",
                 "aqua": "cyan", "gold": "yellow", "golden": "yellow", "crimson": "red",
                 "scarlet": "red", "navy": "blue"}
VERBOS_COR = {
    "evitar": ("avoid", "dodge", "stay away from", "don't touch", "do not touch",
               "steer clear of", "escape from"),
    "ficar": ("stay on", "stay inside", "stay within", "stay in", "keep on", "remain on",
              "follow", "ride"),
    "pegar": ("collect", "pick up", "gather", "grab", "eat", "get", "catch", "touch"),
}
LARGURA_TRABALHO = 400       # largura máxima (px) do quadro reduzido usado pela percepção por cor
BORDA_FAIXA = 3.0            # distância à borda do campo (em meias-larguras do avatar) que já é "colado"
BORDA_PESO = 3.0             # nota perdida por terminar colado na borda (0 desliga)


def objetivos_de_cor(texto: str) -> dict[str, list[str]]:
    """Extrai do texto as cores a ficar em cima, pegar e evitar.

    Uma cor é ligada ao verbo mais próximo antes dela, na mesma frase, a até
    quatro palavras ("stay on the green line" -> ficar: green).
    """
    objetivos: dict[str, list[str]] = {"ficar": [], "pegar": [], "evitar": []}
    for frase in re.split(r"[.;!?]", texto.lower()):
        verbos = []
        for tipo, lista in VERBOS_COR.items():
            for verbo in lista:
                for m in re.finditer(rf"\b{re.escape(verbo)}\b", frase):
                    verbos.append((m.start(), m.end(), tipo))
        # "touch" dentro de "don't touch" não conta como pegar
        verbos = [v for v in verbos if not any(o != v and o[0] <= v[0] and v[1] <= o[1] for o in verbos)]
        for m in re.finditer(r"\b[a-z]+\b", frase):
            cor = SINONIMOS_COR.get(m.group(0), m.group(0))
            if cor not in CLASSES_COR:
                continue
            antes = [v for v in verbos if v[1] <= m.start() and len(frase[v[1]:m.start()].split()) <= 4]
            if antes:
                tipo = max(antes)[2]
                if cor not in objetivos[tipo]:
                    objetivos[tipo].append(cor)
    return objetivos


def decodificar_rgb(jpeg: bytes, largura_max: int = LARGURA_TRABALHO) -> np.ndarray:
    """Decodifica o JPEG em RGB reduzido (1/1, 1/2, 1/4 ou 1/8) para no máximo ``largura_max``."""
    imagem = Image.open(io.BytesIO(jpeg))
    largura, altura = imagem.size
    fator = 1
    while largura // fator > largura_max and fator < 8:
        fator *= 2
    imagem.draft("RGB", (max(1, largura // fator), max(1, altura // fator)))
    return np.asarray(imagem.convert("RGB"))


def _rotular_cores_exato(rgb: np.ndarray) -> np.ndarray:
    """Rótulo de cor por pixel pelo HSV (0 = sem cor nítida; i = ``CLASSES_COR[i - 1]``)."""
    c = rgb.astype(np.float32) / 255.0
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    maximo, minimo = c.max(axis=2), c.min(axis=2)
    delta = maximo - minimo
    saturacao = np.where(maximo > 0, delta / np.maximum(maximo, 1e-6), 0.0)
    d = np.maximum(delta, 1e-6)
    matiz = np.where(maximo == r, ((g - b) / d) % 6,
                     np.where(maximo == g, (b - r) / d + 2, (r - g) / d + 4)) * 60.0
    rotulos = np.zeros(maximo.shape, dtype=np.uint8)
    saturado = (saturacao >= 0.45) & (maximo >= 0.35)
    for i, nome in enumerate(FAIXAS_MATIZ, start=1):
        dentro = np.zeros_like(saturado)
        for inicio, fim in FAIXAS_MATIZ[nome]:
            dentro |= (matiz >= inicio) & (matiz < fim)
        rotulos[saturado & dentro] = i
    rotulos[maximo < 0.18] = CLASSES_COR.index("black") + 1
    rotulos[(saturacao < 0.12) & (maximo > 0.9)] = CLASSES_COR.index("white") + 1
    return rotulos


def _tabela_cores() -> np.ndarray:
    """Tabela de rótulos para RGB quantizado em 5 bits por canal (32768 cores, centro de cada célula)."""
    niveis = (np.arange(32) * 8 + 4).astype(np.uint8)
    r, g, b = np.meshgrid(niveis, niveis, niveis, indexing="ij")
    return _rotular_cores_exato(np.stack([r, g, b], axis=-1).reshape(-1, 1, 3)).ravel()


TABELA_CORES = _tabela_cores()


def classificar_cores(rgb: np.ndarray) -> np.ndarray:
    """Rótulo de cor por pixel (0 = sem cor nítida; i = ``CLASSES_COR[i - 1]``), por tabela."""
    q = rgb >> 3
    indice = (q[..., 0].astype(np.int32) << 10) | (q[..., 1].astype(np.int32) << 5) | q[..., 2]
    return TABELA_CORES[indice]


def componentes(rotulos: np.ndarray, validos: np.ndarray,
                max_corridas: int = 4000) -> list[tuple[int, int, int, int, int, int]]:
    """Componentes conexos (4-vizinhança) de mesmo rótulo, para os rótulos com ``validos[r]``.

    Devolve (rótulo, y0, y1, x0, x1, área), fins exclusivos. Acha de uma vez
    as corridas horizontais de rótulo constante da imagem toda e une as de
    linhas vizinhas com o mesmo rótulo (union-find sobre corridas): custa
    poucas corridas por objeto, em vez de um laço por pixel ou por cor.
    Com mais de ``max_corridas`` corridas (textura), devolve [].
    """
    altura, largura = rotulos.shape
    plano = np.concatenate([rotulos, np.full((altura, 1), 255, dtype=rotulos.dtype)], axis=1).ravel()
    inicios = np.concatenate([[0], np.flatnonzero(plano[1:] != plano[:-1]) + 1])
    fins = np.concatenate([inicios[1:], [plano.size]])
    rotulo_corrida = plano[inicios]
    manter = (rotulo_corrida != 255) & validos[np.minimum(rotulo_corrida, len(validos) - 1)] \
        & (rotulo_corrida < len(validos))
    inicios, fins, rotulo_corrida = inicios[manter], fins[manter], rotulo_corrida[manter]
    n = len(inicios)
    if n == 0 or n > max_corridas:
        return []
    ys, x0s = np.divmod(inicios, largura + 1)
    x1s = x0s + (fins - inicios)
    pai = list(range(n))

    def raiz(i: int) -> int:
        while pai[i] != i:
            pai[i] = pai[pai[i]]
            i = pai[i]
        return i

    inicio = np.searchsorted(ys, np.arange(altura + 1))
    linhas = np.unique(ys)
    for y in linhas[1:][np.diff(linhas) == 1].tolist():      # só linhas com corridas na anterior
        i, fim_a = int(inicio[y - 1]), int(inicio[y])
        j, fim_b = int(inicio[y]), int(inicio[y + 1])
        while i < fim_a and j < fim_b:
            if x0s[i] < x1s[j] and x0s[j] < x1s[i] and rotulo_corrida[i] == rotulo_corrida[j]:
                ri, rj = raiz(i), raiz(j)
                if ri != rj:
                    pai[ri] = rj
            if x1s[i] < x1s[j]:
                i += 1
            else:
                j += 1
    _, grupo = np.unique(np.array([raiz(i) for i in range(n)]), return_inverse=True)
    k = int(grupo.max()) + 1
    y0 = np.full(k, altura)
    y1 = np.zeros(k, dtype=np.int64)
    x0 = np.full(k, largura)
    x1 = np.zeros(k, dtype=np.int64)
    rotulo = np.zeros(k, dtype=np.int64)
    np.minimum.at(y0, grupo, ys)
    np.maximum.at(y1, grupo, ys + 1)
    np.minimum.at(x0, grupo, x0s)
    np.maximum.at(x1, grupo, x1s)
    rotulo[grupo] = rotulo_corrida
    area = np.bincount(grupo, weights=x1s - x0s).astype(int)
    return [(int(rotulo[g]), int(y0[g]), int(y1[g]), int(x0[g]), int(x1[g]), int(area[g]))
            for g in range(k)]


@dataclass
class Objeto:
    """Um objeto na tela, em pixels do viewport."""

    x0: float
    y0: float
    x1: float
    y1: float
    classe: str
    area: float

    @property
    def centro(self) -> tuple[float, float]:
        """Centro do retângulo."""
        return (self.x0 + self.x1) / 2, (self.y0 + self.y1) / 2


def extrair_objetos(rotulos: np.ndarray, escala_x: float, escala_y: float,
                    ignorar: tuple[str, ...] = (), fracao_fundo: float = 0.3,
                    max_objetos: int = 120) -> list[Objeto]:
    """Objetos compactos por cor; partes vizinhas de cores diferentes viram um objeto só.

    Cores que cobrem mais que ``fracao_fundo`` da tela são tratadas como
    fundo, e as de ``ignorar`` (regiões a ficar em cima, que são cenário e,
    cortadas por objetos, viram pedaços) ficam de fora; componentes que
    atravessam mais da metade da tela (linhas, paredes) também.
    """
    altura, largura = rotulos.shape
    contagem = np.bincount(rotulos.ravel(), minlength=len(CLASSES_COR) + 1)
    validos = np.zeros(len(CLASSES_COR) + 1, dtype=bool)
    for i, nome in enumerate(CLASSES_COR, start=1):
        validos[i] = 0 < contagem[i] <= fracao_fundo * rotulos.size and nome not in ignorar
    partes = []
    for rotulo, y0, y1, x0, x1, area in componentes(rotulos, validos):
        if area < 2 or (y1 - y0) > 0.5 * altura or (x1 - x0) > 0.5 * largura:
            continue
        partes.append([y0, y1, x0, x1, area, CLASSES_COR[rotulo - 1]])
    partes = sorted(partes, key=lambda p: -p[4])[:max_objetos]
    # funde faixas de um mesmo retângulo (ex.: barra de vida dentro do avatar): partes que se
    # encostam e têm a mesma largura ou a mesma altura, ou uma dentro da outra. Um objeto que só
    # encosta no avatar (uma colisão) não é fundido, para o rastreador não perder o avatar.
    pai = list(range(len(partes)))

    def raiz(i: int) -> int:
        while pai[i] != i:
            i = pai[i]
        return i

    if len(partes) > 1:
        c = np.array([p[:4] for p in partes])               # y0, y1, x0, x1 (pares comparados de uma vez)
        y0, y1, x0, x1 = (c[:, k:k + 1] for k in range(4))
        encosta = (y0 <= y1.T) & (y0.T <= y1) & (x0 <= x1.T) & (x0.T <= x1)
        mesma_largura = (np.abs(x0 - x0.T) <= 1) & (np.abs(x1 - x1.T) <= 1)
        mesma_altura = (np.abs(y0 - y0.T) <= 1) & (np.abs(y1 - y1.T) <= 1)
        contem = (y0 <= y0.T) & (y1.T <= y1) & (x0 <= x0.T) & (x1.T <= x1)
        juntar = np.triu(encosta & (mesma_largura | mesma_altura | contem | contem.T), k=1)
        for i, j in zip(*np.nonzero(juntar)):
            pai[raiz(int(j))] = raiz(int(i))
    grupos: dict[int, list] = {}
    for i, p in enumerate(partes):
        grupos.setdefault(raiz(i), []).append(p)
    objetos = []
    for membros in grupos.values():
        principal = max(membros, key=lambda p: p[4])
        objetos.append(Objeto(
            x0=min(p[2] for p in membros) * escala_x, y0=min(p[0] for p in membros) * escala_y,
            x1=max(p[3] for p in membros) * escala_x, y1=max(p[1] for p in membros) * escala_y,
            classe=principal[5], area=sum(p[4] for p in membros) * escala_x * escala_y))
    return objetos


# ---------------------------------------------------------------------------
# Percepção em grade (política "turnos")
# ---------------------------------------------------------------------------
N_ROTULOS = len(CLASSES_COR) + 1
ROTULOS_VIVOS = np.array([i + 1 for i, c in enumerate(CLASSES_COR) if c not in ("black", "white")])
GRADE_UNICO = 40.0          # unicidade média (distância RGB ao vizinho mais parecido) de uma célula "única"
GRADE_ALFA_UNICO = 0.3      # peso do quadro novo na média móvel da unicidade
GRADE_MAX_CELULAS = 256     # lado da matriz da média móvel (células absolutas; o resto é cortado)
GRADE_DIST_PAREDE = 18.0    # distância às paredes aprendidas para classificar como parede
GRADE_DIST_CHAO = 14.0      # distância aos chãos aprendidos para classificar como chão
GRADE_DIST_SAIDA = 20.0     # distância (padrão 2x2) a uma saída aprendida
GRADE_CUSTO_DESCONHECIDO = 2.5
GRADE_PENALIDADE_SAIDA = 10.0   # passos extras que uma saída "custa" (pegar o que há perto antes)
GRADE_FRACAO_COR = 0.05     # fração mínima de pixels de uma cor rara para a célula ter um item
GRADE_FRACAO_CELULAS = 0.015    # cor presente em até essa fração das células = rara (item)
GRADE_SEM_ANDAR = 5         # toques seguidos sem o avatar andar = fim de partida (recomeçar)
GRADE_GANHO_TROCA = 2.0     # passos a menos que outro item precisa estar para trocar de alvo
GRADE_JANELA_VAIVEM = 12    # células recentes guardadas para detectar vaivém
GRADE_REPETICOES_VAIVEM = 4 # visitas à mesma célula nessa janela = desiste do alvo
VETOR = {"cima": (0, -1), "baixo": (0, 1), "esquerda": (-1, 0), "direita": (1, 0)}


def celulas_grade(rgb: np.ndarray, rotulos: np.ndarray, ax: float, ay: float, lado: float,
                  margem: float = 0.12) -> dict[str, Any]:
    """Divide o quadro numa grade ancorada no avatar e descreve cada célula inteira.

    ``(ax, ay)`` é o centro da célula do avatar e ``lado`` o tamanho da
    célula, em pixels do quadro reduzido. Cada pixel vai para a sua célula por
    ``bincount`` (sem laço por célula); a faixa de ``margem`` na borda de
    cada célula fica de fora, porque mistura cores da vizinha. Devolve os
    centros (``cx`` por coluna, ``cy`` por linha), a posição do avatar
    (linha, coluna) e, por célula: ``basico`` (RGB médio e desvio do cinza),
    ``padrao`` (RGB médio por quadrante 2x2) e ``cores`` (fração de pixels de
    cada rótulo de cor).
    """
    altura, largura = rotulos.shape
    k0x = -int(np.floor((ax + lado / 2) / lado))
    k0y = -int(np.floor((ay + lado / 2) / lado))
    fx = (np.arange(largura) - ax + lado / 2) / lado - k0x
    fy = (np.arange(altura) - ay + lado / 2) / lado - k0y
    ix, iy = np.floor(fx).astype(int), np.floor(fy).astype(int)
    ncol, nlin = int(ix.max()) + 1, int(iy.max()) + 1
    centros_x = ax + (np.arange(ncol) + k0x) * lado
    centros_y = ay + (np.arange(nlin) + k0y) * lado
    col = np.flatnonzero((centros_x - lado / 2 >= -0.5) & (centros_x + lado / 2 <= largura + 0.5))
    lin = np.flatnonzero((centros_y - lado / 2 >= -0.5) & (centros_y + lado / 2 <= altura + 0.5))
    if len(col) < 2 or len(lin) < 2:
        raise ValueError("grade sem células inteiras")
    rx, ry = fx - ix, fy - iy
    mascara = (((ry >= margem) & (ry <= 1 - margem))[:, None]
               & ((rx >= margem) & (rx <= 1 - margem))[None, :])
    cel = (iy[:, None] * ncol + ix[None, :])[mascara]
    quad = ((ry >= 0.5).astype(int)[:, None] * 2 + (rx >= 0.5).astype(int)[None, :])[mascara]
    n = nlin * ncol
    f = rgb[mascara].astype(np.float32)
    cinza = f.mean(axis=1)
    cont = np.maximum(np.bincount(cel, minlength=n), 1).astype(np.float32)
    media = np.stack([np.bincount(cel, f[:, c], n) for c in range(3)], axis=1) / cont[:, None]
    var = np.bincount(cel, cinza ** 2, n) / cont - media.mean(axis=1) ** 2
    basico = np.concatenate([media, np.sqrt(np.maximum(var, 0))[:, None]], axis=1)
    cq = cel * 4 + quad
    contq = np.maximum(np.bincount(cq, minlength=4 * n), 1).astype(np.float32)
    padrao = (np.stack([np.bincount(cq, f[:, c], 4 * n) for c in range(3)], axis=1)
              / contq[:, None]).reshape(n, 12)
    cores = np.bincount(cel * N_ROTULOS + rotulos[mascara].astype(np.int64),
                        minlength=n * N_ROTULOS).reshape(n, N_ROTULOS) / cont[:, None]
    sel = (lin[:, None] * ncol + col[None, :]).ravel()
    forma = (len(lin), len(col))
    return {"cx": centros_x[col], "cy": centros_y[lin],
            "avatar": (int(-k0y - lin[0]), int(-k0x - col[0])),
            "basico": basico[sel].reshape(forma + (4,)),
            "padrao": padrao[sel].reshape(forma + (12,)),
            "cores": cores[sel].reshape(forma + (N_ROTULOS,))}


def cores_raras(cores: np.ndarray, max_frac_celulas: float = GRADE_FRACAO_CELULAS) -> np.ndarray:
    """Rótulos de cor nítida presentes em poucas células (itens), não espalhados (cenário).

    A presença conta com qualquer pitada da cor (>1% dos pixels da célula):
    uma cor de cenário (grama, pedrinhas) aparece pouco em muitas células e
    não vira item só porque em poucas delas passa do limiar de item.
    """
    presente = (cores > 0.01).reshape(-1, cores.shape[-1])
    n = presente.sum(axis=0)
    raras = np.zeros(cores.shape[-1], dtype=bool)
    raras[ROTULOS_VIVOS] = (n[ROTULOS_VIVOS] > 0) & (n[ROTULOS_VIVOS] <= max(3, max_frac_celulas * len(presente)))
    return raras


def unicidade(padrao: np.ndarray) -> np.ndarray:
    """Distância de cada célula à célula mais parecida (padrão 2x2); alta = célula única."""
    v = padrao.reshape(-1, padrao.shape[-1]).astype(np.float64)
    sq = (v ** 2).sum(axis=1)
    dist = sq[:, None] + sq[None, :] - 2 * v @ v.T
    np.fill_diagonal(dist, np.inf)
    return np.sqrt(np.maximum(dist.min(axis=1), 0)).reshape(padrao.shape[:2])


def distancia_minima(caract: np.ndarray, prototipos: list[np.ndarray]) -> np.ndarray:
    """Distância euclidiana de cada célula ao protótipo mais próximo (inf sem protótipos)."""
    if not prototipos:
        return np.full(caract.shape[:-1], np.inf)
    p = np.array(prototipos[-40:])
    return np.sqrt(((caract[..., None, :] - p) ** 2).sum(axis=-1)).min(axis=-1)


def deslocamento_por_cor(antes: np.ndarray, depois: np.ndarray, direcao: tuple[int, int],
                         s_max: int) -> tuple[int, float, int, tuple[float, float]] | None:
    """Qual cor nítida e pouco comum andou ``s`` pixels na direção da tecla.

    Para cada rótulo vivo, pega os pixels que eram dessa cor e deixaram de
    ser, e conta, para cada deslocamento s, quantos reaparecem s pixels
    adiante na direção ``direcao``. Devolve (rótulo, s, acertos, centro novo)
    do melhor par, ou None se nada andou de forma consistente.
    """
    altura, largura = antes.shape
    contagem = np.bincount(antes.ravel(), minlength=N_ROTULOS)
    s = np.arange(2, max(3, s_max))
    melhor = None
    for c in ROTULOS_VIVOS.tolist():
        if contagem[c] == 0 or contagem[c] > 0.01 * antes.size:
            continue
        ys, xs = np.nonzero((antes == c) & (depois != c))
        if len(ys) < 4:
            continue
        if len(ys) > 400:
            ys, xs = ys[:: len(ys) // 400 + 1], xs[:: len(xs) // 400 + 1]
        ny = ys[:, None] + s[None, :] * direcao[1]
        nx = xs[:, None] + s[None, :] * direcao[0]
        dentro = (ny >= 0) & (ny < altura) & (nx >= 0) & (nx < largura)
        acerto = dentro & (depois[np.clip(ny, 0, altura - 1), np.clip(nx, 0, largura - 1)] == c)
        n = acerto.sum(axis=0)
        k = int(np.argmax(n))
        if n[k] >= 6 and (melhor is None or n[k] > melhor[2]):
            centro = (float(nx[acerto[:, k], k].mean()), float(ny[acerto[:, k], k].mean()))
            melhor = (c, float(s[k]), int(n[k]), centro)
    return melhor


def localizar_cor(rotulos: np.ndarray, rotulo: int, centro: tuple[float, float] | None,
                  raio: float) -> tuple[float, float] | None:
    """Centro dos pixels de um rótulo perto de ``centro`` (ou do maior aglomerado, sem centro)."""
    ys, xs = np.nonzero(rotulos == rotulo)
    if len(xs) < 3:
        return None
    if centro is None:
        centro = (float(np.median(xs)), float(np.median(ys)))
    perto = (np.abs(xs - centro[0]) <= raio) & (np.abs(ys - centro[1]) <= raio)
    if perto.sum() < 3:
        return None
    return float(xs[perto].mean()), float(ys[perto].mean())


def caminhos(custo: np.ndarray, inicio: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Dijkstra na grade (4 vizinhos): distância e primeira direção (0-3, -1 = nenhuma) por célula.

    ``custo[l, c]`` é o custo de entrar na célula (inf = parede).
    """
    nlin, ncol = custo.shape
    dist = np.full(custo.shape, np.inf)
    primeira = np.full(custo.shape, -1, dtype=int)
    dist[inicio] = 0.0
    fila = [(0.0, inicio[0], inicio[1])]
    passos = [(-1, 0), (1, 0), (0, -1), (0, 1)]          # cima, baixo, esquerda, direita
    while fila:
        d, l, c = heapq.heappop(fila)
        if d > dist[l, c]:
            continue
        for k, (dl, dc) in enumerate(passos):
            nl, nc = l + dl, c + dc
            if 0 <= nl < nlin and 0 <= nc < ncol and np.isfinite(custo[nl, nc]):
                nd = d + custo[nl, nc]
                if nd < dist[nl, nc]:
                    dist[nl, nc] = nd
                    primeira[nl, nc] = k if (l, c) == inicio else primeira[l, c]
                    heapq.heappush(fila, (nd, nl, nc))
    return dist, primeira


@dataclass
class Trilha:
    """Um objeto acompanhado entre quadros."""

    objeto: Objeto
    velocidade: tuple[float, float] = (0.0, 0.0)     # px por passo de decisão
    pontos: float = 0.0                              # evidência de ser o avatar
    visto: int = 0                                   # último passo em que apareceu


class Rastreador:
    """Acompanha objetos entre quadros e descobre qual deles é o avatar.

    O avatar é o objeto cujo deslocamento acompanha o comando de movimento
    enviado (o efeito de um comando aparece dois quadros depois: o quadro de
    uma observação é desenhado antes das entradas aplicadas nela).
    """

    LIMIAR_AVATAR = 2.5

    def __init__(self) -> None:
        self.trilhas: dict[int, Trilha] = {}
        self.proximo = 0
        self.avatar: int | None = None

    def atualizar(self, objetos: list[Objeto], comando: tuple[float, float, float],
                  passo: int, raio: float, desloc_avatar: tuple[float, float] = (0.0, 0.0)) -> None:
        """Associa os objetos às trilhas e pontua quem se moveu como mandado.

        ``comando`` é (ux, uy, duração) do comando cujo efeito aparece entre o
        quadro anterior e este; ``desloc_avatar`` é o deslocamento esperado
        do avatar por esse comando: ele é procurado perto de onde deveria
        estar, num raio pequeno (o tamanho dele mais 20 % do deslocamento).
        """
        ids = list(self.trilhas)
        pares: list[tuple[float, int, int]] = []
        if ids and objetos:
            # cada trilha é procurada onde deveria estar agora (posição + velocidade), o que
            # evita trocar dois objetos próximos que andam juntos; o avatar, onde o comando o
            # levaria, num raio do tamanho dele (distâncias calculadas todas de uma vez)
            trilhas = [self.trilhas[tid] for tid in ids]
            previsto = np.array([[(t.objeto.x0 + t.objeto.x1) / 2 + t.velocidade[0],
                                  (t.objeto.y0 + t.objeto.y1) / 2 + t.velocidade[1]] for t in trilhas])
            area_t = np.array([max(t.objeto.area, 1e-6) for t in trilhas])
            limite = np.full(len(ids), raio)
            minimo, maximo = np.full(len(ids), 0.4), np.full(len(ids), 2.5)
            if self.avatar in self.trilhas:
                i = ids.index(self.avatar)
                o = trilhas[i].objeto
                previsto[i] = ((o.x0 + o.x1) / 2 + desloc_avatar[0], (o.y0 + o.y1) / 2 + desloc_avatar[1])
                limite[i] = max(o.x1 - o.x0, o.y1 - o.y0) + 0.2 * float(np.hypot(*desloc_avatar))
                minimo[i], maximo[i] = 0.3, 3.0
            centros = np.array([[(o.x0 + o.x1) / 2, (o.y0 + o.y1) / 2] for o in objetos])
            area_o = np.array([o.area for o in objetos])
            distancia = np.hypot(centros[None, :, 0] - previsto[:, None, 0],
                                 centros[None, :, 1] - previsto[:, None, 1])
            razao = area_o[None, :] / area_t[:, None]
            ok = (distancia <= limite[:, None]) & (razao >= minimo[:, None]) & (razao <= maximo[:, None])
            linhas, colunas = np.nonzero(ok)
            ordem = np.argsort(distancia[linhas, colunas], kind="stable")
            pares = [(0.0, ids[int(linhas[j])], int(colunas[j])) for j in ordem]
        usadas_t, usados_o = set(), set()
        ux, uy, duracao = comando
        for _, tid, k in pares:
            if tid in usadas_t or k in usados_o:
                continue
            usadas_t.add(tid)
            usados_o.add(k)
            trilha = self.trilhas[tid]
            ax, ay = trilha.objeto.centro
            bx, by = objetos[k].centro
            dx, dy = bx - ax, by - ay
            if tid == self.avatar or trilha.visto < passo - 1:
                trilha.velocidade = (dx, dy)
            else:                                    # média móvel: velocidades mudam devagar
                trilha.velocidade = (0.5 * trilha.velocidade[0] + 0.5 * dx,
                                     0.5 * trilha.velocidade[1] + 0.5 * dy)
            if duracao > 0:
                trilha.pontos += (dx * ux + dy * uy) / (np.hypot(dx, dy) + 0.01 * raio)
            else:
                trilha.pontos -= 0.5 * min(1.0, np.hypot(dx, dy) / (0.3 * raio))
            trilha.pontos *= 0.97
            trilha.objeto = objetos[k]
            trilha.visto = passo
        # objeto novo herda a velocidade mediana dos da mesma cor (ex.: blocos que caem juntos)
        por_classe: dict[str, list[tuple[float, float]]] = {}
        for tid in usadas_t:
            if tid != self.avatar:
                trilha = self.trilhas[tid]
                por_classe.setdefault(trilha.objeto.classe, []).append(trilha.velocidade)
        for k in range(len(objetos)):
            if k not in usados_o:
                vels = por_classe.get(objetos[k].classe)
                vel = tuple(float(v) for v in np.median(np.array(vels), axis=0)) if vels else (0.0, 0.0)
                self.trilhas[self.proximo] = Trilha(objetos[k], velocidade=vel, visto=passo)
                self.proximo += 1
        # trilhas perdidas por mais de 5 passos saem (o avatar aguenta mais)
        self.trilhas = {tid: t for tid, t in self.trilhas.items()
                        if passo - t.visto <= (25 if tid == self.avatar else 5)}
        candidatas = [(t.pontos, tid) for tid, t in self.trilhas.items() if t.visto == passo]
        melhor = max(candidatas, default=(0.0, None))
        if melhor[0] >= self.LIMIAR_AVATAR:
            self.avatar = melhor[1]
        elif self.avatar is not None and self.avatar not in self.trilhas:
            self.avatar = None

    def avatar_visivel(self, passo: int) -> Trilha | None:
        """A trilha do avatar, se foi vista neste passo."""
        if self.avatar is None:
            return None
        trilha = self.trilhas.get(self.avatar)
        return trilha if trilha is not None and trilha.visto == passo else None


def _caixas(trilhas: list[Trilha]) -> np.ndarray:
    """Matriz (n, 6) com x0, y0, x1, y1, vx, vy (velocidade em px por passo de decisão)."""
    return np.array([[t.objeto.x0, t.objeto.y0, t.objeto.x1, t.objeto.y1, *t.velocidade]
                     for t in trilhas], dtype=float).reshape(-1, 6)


def _colisoes(caixas: np.ndarray, tempos: np.ndarray, ax: np.ndarray, ay: np.ndarray,
              meia_l: float, meia_a: float, margem: float) -> np.ndarray:
    """Para cada tempo, o avatar (centros ax, ay) encosta em alguma caixa em movimento?"""
    dx, dy = caixas[:, 4:5] * tempos, caixas[:, 5:6] * tempos
    return ((ax + meia_l + margem > caixas[:, 0:1] + dx) & (ax - meia_l - margem < caixas[:, 2:3] + dx)
            & (ay + meia_a + margem > caixas[:, 1:2] + dy)
            & (ay - meia_a - margem < caixas[:, 3:4] + dy)).any(axis=0)


def estimar_campo(rgb: np.ndarray, ex: float, ey: float,
                  limiar: int = 30, frac_min: float = 0.5) -> tuple[float, float, float, float] | None:
    """Caixa (x0, y0, x1, y1), em px da tela, da área de jogo dentro de uma moldura de cor lisa.

    A cor da moldura é a mediana da borda do quadro; linhas e colunas com
    mais de ``frac_min`` dos pixels diferentes dela formam o campo. Devolve
    None se não há moldura (campo = tela inteira) ou se a caixa é pequena
    demais para ser o campo (menos de 1/4 da tela em algum eixo).
    """
    altura, largura = rgb.shape[:2]
    borda = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]]).astype(np.int16)
    if np.abs(borda - np.median(borda, axis=0)).max(axis=1).mean() > limiar / 2:
        return None                                         # borda variada: sem moldura lisa
    diferente = np.abs(rgb.astype(np.int16) - np.median(borda, axis=0)).max(axis=2) > limiar
    linhas = np.flatnonzero(diferente.mean(axis=1) > frac_min)
    colunas = np.flatnonzero(diferente.mean(axis=0) > frac_min)
    if len(linhas) < altura / 4 or len(colunas) < largura / 4:
        return None
    return (colunas[0] * ex, linhas[0] * ey, (colunas[-1] + 1) * ex, (linhas[-1] + 1) * ey)


def planejar_movimento(avatar: Trilha, desloc_em_curso: tuple[float, float], quadros_em_curso: float,
                       evitar: list[Trilha], pegar: list[Trilha], ficar: np.ndarray | None,
                       velocidade_px_quadro: float, direcoes: dict[str, tuple[int, int]],
                       largura: int, altura: int, grade: int = 4,
                       duracoes: tuple[int, ...] = (1, 2, 3, 4, 6, 8),
                       campo: tuple[float, float, float, float] | None = None) -> tuple[list[str], int, float]:
    """Escolhe teclas e duração do próximo comando simulando até 4 passos à frente.

    O tempo é contado em passos de decisão a partir deste quadro: o comando
    em curso age de 0 até ``quadros_em_curso / grade`` e o candidato a partir
    de 1 (o ponto seguinte da grade). Para cada combinação de direção e
    duração (``duracoes``, em quadros), a trajetória do avatar e a dos
    objetos (velocidade de cada trilha) são amostradas a cada 1/4 de passo,
    para não "atravessar" objetos rápidos entre amostras. Nota: colisão com
    algo a evitar (-10 por passo encostado), encostar em algo a pegar (+2),
    estar sobre a região a ficar (+3 por passo, ou menos a distância até ela)
    e um custo pequeno por quadro de movimento. O avatar fica preso ao
    ``campo`` (ou à tela) e perde nota por terminar colado na borda, onde
    fica encurralado por objetos que chegam. Devolve (teclas, duração em
    quadros, nota).
    """
    o = avatar.objeto
    cx0, cy0 = o.centro
    meia_l, meia_a = (o.x1 - o.x0) / 2, (o.y1 - o.y0) / 2
    x_min, y_min, x_max, y_max = campo if campo is not None else (0.0, 0.0, float(largura), float(altura))
    x_min, x_max = x_min + meia_l, max(x_max - meia_l, x_min + meia_l)
    y_min, y_max = y_min + meia_a, max(y_max - meia_a, y_min + meia_a)
    faixa_x, faixa_y = BORDA_FAIXA * max(meia_l, 1.0), BORDA_FAIXA * max(meia_a, 1.0)
    margem = 0.15 * max(meia_l, meia_a)
    tempos = np.arange(0.25, 4.01, 0.25)
    peso = np.clip(1.25 - tempos / 4, 0.4, 1.0)
    feito = np.clip(tempos * grade / quadros_em_curso, 0, 1) if quadros_em_curso > 0 else np.ones_like(tempos)
    base_x, base_y = cx0 + desloc_em_curso[0] * feito, cy0 + desloc_em_curso[1] * feito
    caixas_evitar, caixas_pegar = _caixas(evitar), _caixas(pegar)
    finais = tempos >= 2                       # amostras usadas para "ficar em cima"
    candidatos: list[tuple[list[str], tuple[int, int]]] = [([], (0, 0))]
    nomes = list(direcoes)
    for i, a in enumerate(nomes):
        candidatos.append(([a], direcoes[a]))
        for b in nomes[i + 1:]:
            va, vb = direcoes[a], direcoes[b]
            if va[0] * vb[0] + va[1] * vb[1] == 0 and (va[0] + vb[0], va[1] + vb[1]) != (0, 0):
                candidatos.append(([a, b], (va[0] + vb[0], va[1] + vb[1])))
    melhor: tuple[float, list[str], int] = (-1e9, [], 0)
    for teclas, (vx, vy) in candidatos:
        norma = float(np.hypot(vx, vy)) or 1.0
        for duracao in ((0,) if not teclas else duracoes):
            andado = np.clip((tempos - 1) * grade / duracao, 0, 1) if duracao else np.zeros_like(tempos)
            passo_px = velocidade_px_quadro * duracao
            ax = np.clip(base_x + vx / norma * passo_px * andado, x_min, x_max)
            ay = np.clip(base_y + vy / norma * passo_px * andado, y_min, y_max)
            nota = -0.05 * duracao
            if BORDA_PESO:
                perto_x = np.clip(1 - np.minimum(ax[finais] - x_min, x_max - ax[finais]) / faixa_x, 0, 1)
                perto_y = np.clip(1 - np.minimum(ay[finais] - y_min, y_max - ay[finais]) / faixa_y, 0, 1)
                nota -= BORDA_PESO * float(np.mean(np.maximum(perto_x, perto_y)))
            if len(caixas_evitar):
                bate = _colisoes(caixas_evitar, tempos, ax, ay, meia_l, meia_a, margem)
                nota -= 10 * float(np.sum(peso * bate)) / 4
            if len(caixas_pegar):
                pega = _colisoes(caixas_pegar, tempos, ax, ay, meia_l, meia_a, 0)
                nota += 2 * float(np.max(peso * pega))
                fx, fy = ax[-1], ay[-1]
                centros = (caixas_pegar[:, 0:2] + caixas_pegar[:, 2:4]) / 2 + 2 * caixas_pegar[:, 4:6]
                perto = float(np.min(np.hypot(centros[:, 0] - fx, centros[:, 1] - fy)))
                nota -= 0.1 * min(perto / max(meia_l, 1.0), 10.0) * (0.2 if ficar is not None else 1.0)
            if ficar is not None and len(ficar):
                for x, y, w in zip(ax[finais][::4], ay[finais][::4], peso[finais][::4]):
                    fora_x = np.maximum(np.abs(ficar[:, 0] - x) - meia_l, 0)
                    fora_y = np.maximum(np.abs(ficar[:, 1] - y) - meia_a, 0)
                    distancia = float(np.min(np.hypot(fora_x, fora_y)))
                    nota += w * (3.0 if distancia <= 0.5 else -min(distancia / max(meia_l, 1.0), 6.0))
            if nota > melhor[0]:
                melhor = (nota, teclas, duracao)
    return melhor[1], melhor[2], melhor[0]


# ---------------------------------------------------------------------------
# Agente
# ---------------------------------------------------------------------------
class EstadoJogo:
    """Estado de um jogo (reiniciado a cada jogo novo, reload ou relaunch)."""

    def __init__(self, obs: Observation, tools: list[ToolSpec]) -> None:
        info = obs.info or {}
        props = next(t for t in tools if t.name == "click").parameters["properties"]
        self.largura = int(info.get("width") or props["x"]["maximum"] + 1)
        self.altura = int(info.get("height") or props["y"]["maximum"] + 1)
        self.perfil = interpretar_controles(str(info.get("description", "")),
                                            str(info.get("controls", "")))
        self.rng = random.Random(SEMENTE)
        self.inicio_s = obs.elapsed_s
        self.proxima_decisao_s = -1.0
        self.anterior: np.ndarray | None = None       # quadro reduzido do passo anterior
        self.recentes: list[np.ndarray] = []          # últimos quadros reduzidos (detecção de ciclo)
        self.ultimo_movimento_s = obs.elapsed_s        # último instante em que a tela mudou
        self.acoes_desde_movimento = 0
        self.passos_abertura = 0
        # menus
        self.proxima_busca_botao_s = -1.0
        self.falhas_botao: dict[tuple[int, int], int] = {}
        self.clique_pendente: tuple[tuple[int, int], np.ndarray, float] | None = None
        self.recuperacoes = 0
        self.rodizio = 0                                  # próxima opção de recuperação a tentar
        self.ultima_recuperacao_s = -1e9
        # políticas
        self.direcao = self.rng.choice(list(OPOSTA))
        self.passos_direcao = 0
        self.alvo = (0.5, 0.5)
        # percepção por cor (política "cores")
        self.passo = 0
        self.rastreador = Rastreador()
        self.comandos: list[tuple[float, float, float]] = []   # por passo: (ux, uy, quadros)
        self.comando_atual = (0.0, 0.0, 0.0)
        self.velocidade_avatar = 0.02 * max(self.largura, self.altura)   # px por quadro, estimada
        self.campo: tuple[float, float, float, float] | None = None       # área de jogo (px da tela)
        self.ultimo_avatar_s = obs.elapsed_s                  # último instante com avatar visível
        self.avatar_ja_visto = False
        self.grade = int(info.get("grid_frames") or 4)
        self.ficar_pts: np.ndarray | None = None              # pontos da região a ficar em cima
        self.ficar_passo = -10 ** 9
        self.sonda = 0
        self.imagem = b""                                 # JPEG da observação atual
        # grade (política "turnos"): avatar, tamanho da célula e o que já se aprendeu
        self.g_rotulo: int | None = None                  # cor do avatar
        self.g_lado: float | None = None                  # lado da célula (px do quadro reduzido)
        self.g_pos: tuple[float, float] | None = None     # centro do avatar (px do quadro reduzido)
        self.g_votos: dict[int, list[float]] = {}         # sondagem: deslocamentos por cor
        self.g_sondas = 0
        self.g_falhou = False                             # sem avatar: volta ao passeio aleatório
        self.g_pendente: dict[str, Any] | None = None     # tecla enviada aguardando resultado
        self.g_paredes: list[np.ndarray] = []             # características de células que bloquearam
        self.g_chaos: list[np.ndarray] = []               # características de células pisadas
        self.g_saidas: list[np.ndarray] = []              # padrões de células que trocaram o nível
        self.g_bloqueados: list[tuple[float, float]] = [] # alvos abandonados neste nível
        self.g_unicidade = np.full((GRADE_MAX_CELULAS, GRADE_MAX_CELULAS), np.nan)  # média móvel por célula
        self.g_alvo: tuple[float, float] | None = None
        self.g_falhas_alvo = 0
        self.g_sem_mudanca = 0
        self.g_sem_andar = 0                              # toques seguidos sem o avatar andar
        self.g_dirs_falhas: set[str] = set()              # direções que não andaram desde o último passo
        self.g_historico: list[tuple[int, int]] = []      # posições recentes (em células), contra vaivém
        self.g_niveis = 0
        self.g_ultima_s = obs.elapsed_s                   # último toque enviado
        self.g_resultado = ""                             # efeito do último toque (diagnóstico)

    # utilidades ------------------------------------------------------------
    def ponto(self, fx: float, fy: float, margem: float = 0.04) -> dict[str, int]:
        """Converte frações em coordenadas do viewport, longe das bordas (bordas rolam a câmera)."""
        fx = min(max(fx, margem), 1 - margem)
        fy = min(max(fy, margem), 1 - margem)
        return {"x": int(fx * (self.largura - 1)), "y": int(fy * (self.altura - 1))}


class Agent:
    """Agente generalista heurístico; um objeto joga todos os jogos em sequência."""

    def __init__(self) -> None:
        self.ultimo_elapsed = float("inf")
        self.estado: EstadoJogo | None = None
        self.reinicios_pagina = 0

    # contrato ----------------------------------------------------------------
    def step(self, obs: Observation, tools: list[ToolSpec]) -> Action:
        """Uma decisão; qualquer erro interno vira ``skip`` (e vai para o log)."""
        try:
            return self._step(obs, tools)
        except Exception as erro:            # noqa: BLE001 - nunca derrubar o episódio
            print(f"[agent {VERSAO}] erro em step: {type(erro).__name__}: {erro}", flush=True)
            return Action("skip", {}, {"erro": type(erro).__name__})

    def _step(self, obs: Observation, tools: list[ToolSpec]) -> Action:
        jogo_novo = obs.elapsed_s < self.ultimo_elapsed or (
            obs.elapsed_s == self.ultimo_elapsed and not obs.last_action)
        reiniciou = any(d.get("code") in REINICIOS
                        for d in (obs.last_action or {}).get("dropped", []) or [])
        if jogo_novo:
            self.reinicios_pagina = 0
        if jogo_novo or reiniciou or self.estado is None:
            if reiniciou and not jogo_novo:
                self.reinicios_pagina += 1
            self.estado = EstadoJogo(obs, tools)
            print(f"[agent {VERSAO}] jogo {'novo' if jogo_novo else 'reiniciado'} t={obs.elapsed_s:.1f}"
                  f" {self.estado.largura}x{self.estado.altura} perfil={self.estado.perfil.resumo()}",
                  flush=True)
        self.ultimo_elapsed = obs.elapsed_s
        e = self.estado
        t = obs.elapsed_s

        atual = decodificar_cinza(obs.image, ESCALA_MUDANCA)
        anterior, e.anterior = e.anterior, atual
        # "movimento" = quadro diferente de todos os recentes: uma tela que só pisca ou
        # repete um ciclo curto (ex.: fim de partida com animação) conta como parada.
        if all(pixels_mudados(atual, f) > PIXELS_PARADO for f in e.recentes):
            e.ultimo_movimento_s = t
            e.acoes_desde_movimento = 0
        e.recentes = (e.recentes + [atual])[-QUADROS_CICLO:]
        e.imagem = obs.image
        if e.perfil.politica == "cores":
            self._perceber(e, obs)
        acao = self._decidir(e, obs, t, atual, anterior)
        e.comandos = (e.comandos + [e.comando_atual])[-8:]
        e.comando_atual = (0.0, 0.0, 0.0)
        e.passo += 1
        return acao

    def _decidir(self, e: EstadoJogo, obs: Observation, t: float, atual: np.ndarray,
                 anterior: np.ndarray | None) -> Action:
        """Camadas de decisão: abertura, menus, travamento e a política de jogo."""
        # 1) resultado de um clique em botão: a tela mudou?
        if e.clique_pendente and t >= e.clique_pendente[2]:
            chave, antes, _ = e.clique_pendente
            e.clique_pendente = None
            if pixels_mudados(atual, antes) < 0.05 * atual.size:
                e.falhas_botao[chave] = e.falhas_botao.get(chave, 0) + 1

        # 2) abertura: teclas de início nos primeiros passos
        if e.passos_abertura < 2 and (e.perfil.inicio or not e.perfil.clique_inicio):
            e.passos_abertura += 1
            teclas = e.perfil.inicio or ["Space", "Enter"]
            tecla = teclas[(e.passos_abertura - 1) % len(teclas)]
            return self._enviar(e, t, Action("press_key", {"key": tecla}), 0.3, "abertura")

        # 3) menus: botão centralizado na tela
        if e.perfil.clique_inicio and t >= e.proxima_busca_botao_s:
            e.proxima_busca_botao_s = t + 0.8
            acao = self._clicar_botao(e, obs, atual, t)
            if acao is not None:
                return acao

        # 4) travamento: tela parada apesar das ações (ou, com avatar conhecido, o avatar
        #    sumiu e a tela congelou: fim de partida, que vale tratar mais cedo)
        parado = t - e.ultimo_movimento_s
        sumiu = e.avatar_ja_visto and t - e.ultimo_avatar_s >= 1.0 and parado >= 1.0
        if ((parado >= SEGUNDOS_TRAVADO and e.acoes_desde_movimento >= MIN_ACOES_TRAVADO) or sumiu) \
                and t >= e.proxima_decisao_s:
            return self._recuperar(e, obs, atual, t)

        if t < e.proxima_decisao_s:
            return Action("skip")
        politica = {"turnos": self._grade, "tempo_real": self._tempo_real,
                    "mouse": self._mouse, "cores": self._cores}[e.perfil.politica]
        return politica(e, t, atual, anterior)

    # percepção por cor ----------------------------------------------------------
    @staticmethod
    def _perceber(e: EstadoJogo, obs: Observation) -> None:
        """Atualiza objetos, avatar, velocidade do avatar e a região a ficar em cima."""
        rgb = decodificar_rgb(obs.image)
        rotulos = classificar_cores(rgb)
        altura, largura = rotulos.shape
        ex, ey = e.largura / largura, e.altura / altura
        comando = e.comandos[-2] if len(e.comandos) >= 2 else (0.0, 0.0, 0.0)
        esperado = (comando[0] * comando[2] * e.velocidade_avatar,
                    comando[1] * comando[2] * e.velocidade_avatar)
        objetos = extrair_objetos(rotulos, ex, ey, ignorar=tuple(e.perfil.cores.get("ficar", [])))
        e.rastreador.atualizar(objetos, comando, e.passo, raio=0.25 * max(e.largura, e.altura),
                               desloc_avatar=esperado)
        avatar = e.rastreador.avatar_visivel(e.passo)
        if avatar is not None:
            e.ultimo_avatar_s = obs.elapsed_s
            e.avatar_ja_visto = True
            e.campo = estimar_campo(rgb, ex, ey) or e.campo
            if comando[2] >= 1:
                v = (avatar.velocidade[0] * comando[0] + avatar.velocidade[1] * comando[1]) / comando[2]
                if v > 0:
                    limite = 0.2 * max(e.largura, e.altura)
                    e.velocidade_avatar = 0.7 * e.velocidade_avatar + 0.3 * min(max(v, 0.5), limite)
        cores_ficar = e.perfil.cores.get("ficar", [])
        if cores_ficar:
            ys, xs = np.nonzero(np.isin(rotulos, [CLASSES_COR.index(c) + 1 for c in cores_ficar]))
            if len(xs) >= 5:
                passo = max(1, len(xs) // 1500)
                e.ficar_pts = np.stack([(xs[::passo] + 0.5) * ex, (ys[::passo] + 0.5) * ey], axis=1)
                e.ficar_passo = e.passo

    def _cores(self, e: EstadoJogo, t: float, atual: np.ndarray,
               anterior: np.ndarray | None) -> Action:
        """Política guiada pelos objetivos de cor do texto, com o avatar descoberto em jogo.

        Sem avatar identificado, faz uma sondagem simétrica (um quadro para a
        esquerda, um para a direita, ...) para que o rastreador descubra quem
        obedece às teclas sem tirar o avatar do lugar. Com avatar, usa
        :func:`planejar_movimento`.
        """
        p = e.perfil
        vetor = {"cima": (0, -1), "baixo": (0, 1), "esquerda": (-1, 0), "direita": (1, 0)}
        direcoes = {tecla: vetor[d] for d, tecla in p.movimento.items()}
        avatar = e.rastreador.avatar_visivel(e.passo)
        e.proxima_decisao_s = t + 0.15                # decide em todo ponto da grade
        if avatar is None:
            eixo = ("esquerda", "direita") if "esquerda" in p.movimento else ("cima", "baixo")
            direcao = eixo[e.sonda % 2]
            e.sonda += 1
            teclas, duracao = [p.movimento[direcao]], 1
            nota = 0.0
        else:
            def ativas(classes: list[str]) -> list[Trilha]:
                return [tr for tid, tr in e.rastreador.trilhas.items()
                        if tid != e.rastreador.avatar and tr.visto >= e.passo - 1
                        and tr.objeto.classe in classes]
            ux, uy, quadros = e.comandos[-1] if e.comandos else (0.0, 0.0, 0.0)
            em_curso = (ux * e.velocidade_avatar * quadros, uy * e.velocidade_avatar * quadros)
            ficar = e.ficar_pts if e.passo - e.ficar_passo <= 150 else None
            teclas, duracao, nota = planejar_movimento(
                avatar, em_curso, quadros, ativas(p.cores.get("evitar", [])),
                ativas(p.cores.get("pegar", [])), ficar, e.velocidade_avatar, direcoes,
                e.largura, e.altura, grade=e.grade, campo=e.campo)
            if not teclas:
                # ficar parado também é uma decisão: sem isso, um avatar "visto" numa
                # tela de menu estática nunca deixaria a regra de travamento disparar
                e.acoes_desde_movimento += 1
                return Action("skip", {}, {"v": VERSAO, "m": "cores", "nota": round(nota, 2)})
        vx = sum(direcoes[k][0] for k in teclas)
        vy = sum(direcoes[k][1] for k in teclas)
        norma = float(np.hypot(vx, vy)) or 1.0
        e.comando_atual = (vx / norma, vy / norma, float(duracao))
        e.acoes_desde_movimento += 1
        return Action("sequence", {"steps": [{"keys": teclas, "duration_frames": int(duracao)},
                                             {"keys": [], "duration_frames": 0}]},
                      {"v": VERSAO, "m": "cores" if avatar else "sonda", "nota": round(nota, 2)})

    # auxiliares -------------------------------------------------------------
    @staticmethod
    def _enviar(e: EstadoJogo, t: float, acao: Action, espera_s: float, motivo: str) -> Action:
        """Registra a ação enviada e quando decidir de novo."""
        e.proxima_decisao_s = t + espera_s
        e.acoes_desde_movimento += 1
        acao.meta = {"v": VERSAO, "m": motivo}
        return acao

    def _clicar_botao(self, e: EstadoJogo, obs: Observation, atual: np.ndarray,
                      t: float) -> Action | None:
        """Clica no primeiro botão de menu que ainda não falhou; None se não houver."""
        botoes = botoes_de_menu(decodificar_cinza(obs.image, ESCALA_BOTOES), e.largura, e.altura)
        if not botoes:
            return None
        livres = [b for b in botoes if e.falhas_botao.get((b[0] // 40, b[1] // 40), 0) < 2]
        if not livres:                      # todos falharam: começa o rodízio de novo
            e.falhas_botao.clear()
            livres = botoes
        cx, cy, _, _ = livres[0]
        e.clique_pendente = ((cx // 40, cy // 40), atual, t + 0.6)
        x = min(max(cx, 0), e.largura - 1)
        y = min(max(cy, 0), e.altura - 1)
        return self._enviar(e, t, Action("click", {"x": int(x), "y": int(y)}), 0.6, "botao")

    def _recuperar(self, e: EstadoJogo, obs: Observation, atual: np.ndarray, t: float) -> Action:
        """Tela parada: tenta recomeçar (teclas de reinício/início, botão, centro), em rodízio."""
        opcoes: list[Action] = [Action("press_key", {"key": k})
                                for k in dict.fromkeys(e.perfil.reinicio + e.perfil.inicio)]
        botoes = botoes_de_menu(decodificar_cinza(obs.image, ESCALA_BOTOES), e.largura, e.altura)
        if botoes:
            opcoes.append(Action("click", {"x": botoes[0][0], "y": botoes[0][1]}))
        opcoes.append(Action("click", e.ponto(0.5, 0.5)))
        if not e.perfil.inicio:
            opcoes += [Action("press_key", {"key": "Enter"}), Action("press_key", {"key": "Space"})]
        if t - e.ultima_recuperacao_s > 5.0:   # a anterior deu certo (o jogo rodou): recomeça o rodízio
            e.rodizio = 0
        e.ultima_recuperacao_s = t
        acao = opcoes[e.rodizio % len(opcoes)]
        e.rodizio += 1
        e.recuperacoes += 1
        if e.recuperacoes <= 20 or e.recuperacoes % 20 == 0:
            print(f"[agent {VERSAO}] travado t={t:.1f}: {acao.tool} {acao.params}", flush=True)
        return self._enviar(e, t, acao, 0.8, "recuperar")

    # políticas --------------------------------------------------------------
    def _grade(self, e: EstadoJogo, t: float, atual: np.ndarray,
               anterior: np.ndarray | None) -> Action:
        """Jogo em grade por turnos: acha o avatar pela resposta às teclas e vai aos itens.

        Um toque por vez; a próxima decisão só sai quando o efeito do toque
        apareceu e a tela parou (ou após 1 s). Sem avatar conhecido, sonda as
        direções e descobre a cor que anda junto com a tecla e quanto anda
        (= lado da célula). Com avatar, divide a tela em células, marca como
        itens as células com cor nítida rara ou de aparência única, aprende
        paredes (células onde o avatar bateu), chão (células por onde passou)
        e saídas (itens que trocaram o nível), e segue o caminho mais curto
        (Dijkstra) até o item mais perto; saídas custam passos extras, para
        recolher antes o que há por perto.
        """
        if e.g_falhou:
            return self._turnos(e, t, atual, anterior)
        rgb = decodificar_rgb(e.imagem, LARGURA_TRABALHO)
        rotulos = classificar_cores(rgb)
        estavel = anterior is not None and pixels_mudados(atual, anterior) <= PIXELS_PARADO
        e.proxima_decisao_s = t + 0.05
        p = e.g_pendente
        if p is not None:
            if p["rgb"].shape != rgb.shape:       # quadro mudou de tamanho: tudo mudou
                mudados = rgb.shape[0] * rgb.shape[1]
            else:
                mudados = int(np.count_nonzero(np.abs(rgb.astype(np.int16) - p["rgb"]).max(axis=2) > 40))
            if not ((mudados > 2 and estavel and t >= p["t"] + 0.2) or t >= p["t"] + 1.0):
                return Action("skip")
            e.g_pendente = None
            self._grade_resultado(e, p, rgb, rotulos, atual, mudados)
        elif not estavel and t - e.ultimo_movimento_s < 3.0 and t - e.inicio_s < 30:
            return Action("skip")             # animação (abertura do nível): espera parar
        elif not estavel and t - e.g_ultima_s < 3.0:
            return Action("skip")

        # nada muda com as teclas (ou o avatar não anda em direção nenhuma): fim de partida; recomeça.
        # Bater numa parede pode não gastar turno (tela igual): só conta se todas as direções falharam.
        direcoes = [d for d in ("direita", "esquerda", "baixo", "cima") if d in e.perfil.movimento]
        todas_falharam = len(e.g_dirs_falhas) >= len(direcoes)
        if (e.g_rotulo is None and e.g_sem_mudanca >= 3) or \
                (todas_falharam and (e.g_sem_mudanca >= 4 or e.g_sem_andar >= GRADE_SEM_ANDAR)):
            e.g_sem_andar = 0
            e.g_dirs_falhas = set()
            teclas = e.perfil.reinicio + e.perfil.inicio or ["Enter", "Space"]
            tecla = teclas[e.recuperacoes % len(teclas)]
            e.recuperacoes += 1
            print(f"[agent {VERSAO}] grade: sem resposta t={t:.1f}, tecla {tecla}", flush=True)
            e.g_sem_mudanca = 0
            return self._grade_enviar(e, t, "reinicio", tecla, rgb, rotulos, atual, None)

        if e.g_rotulo is None or e.g_lado is None:          # sondagem
            e.g_sondas += 1
            if e.g_sondas > 16:
                e.g_falhou = True
                print(f"[agent {VERSAO}] grade: avatar não encontrado; passeio aleatório", flush=True)
                return self._turnos(e, t, atual, anterior)
            direcao = direcoes[(e.g_sondas - 1) % len(direcoes)]
            return self._grade_enviar(e, t, "mover", direcao, rgb, rotulos, atual, None)
        lado = e.g_lado
        if e.g_pos is None:
            e.g_pos = localizar_cor(rotulos, e.g_rotulo, None, 0.75 * lado)
            if e.g_pos is None:                  # avatar sumiu: sonda de novo
                e.g_rotulo, e.g_votos, e.g_sondas = None, {}, 0
                return Action("skip")
        try:
            g = celulas_grade(rgb, rotulos, e.g_pos[0], e.g_pos[1], lado)
        except ValueError:
            e.g_pos = None
            return Action("skip")
        al, ac = g["avatar"]
        nlin, ncol = g["basico"].shape[:2]
        if not (0 <= al < nlin and 0 <= ac < ncol):
            e.g_pos = None
            return Action("skip")

        cores = g["cores"].copy()
        cores[max(0, al - 1):al + 2, max(0, ac - 1):ac + 2, e.g_rotulo] = 0.0   # rastro do próprio avatar
        item = (cores[..., cores_raras(cores)] > GRADE_FRACAO_COR).any(axis=-1) \
            | (self._unicidade_suave(e, g, lado) > GRADE_UNICO)
        item[al, ac] = False
        dist_parede = distancia_minima(g["basico"], e.g_paredes)
        dist_chao = distancia_minima(g["basico"], e.g_chaos)
        parede = (dist_parede < GRADE_DIST_PAREDE) & (dist_parede < dist_chao) & ~item
        chao = dist_chao < GRADE_DIST_CHAO
        saida = item & (distancia_minima(g["padrao"], e.g_saidas) < GRADE_DIST_SAIDA)
        gx, gy = np.meshgrid(g["cx"], g["cy"])
        # vaivém: o avatar volta muitas vezes à mesma célula sem chegar ao alvo
        celula = (int(round(e.g_pos[0] / lado)), int(round(e.g_pos[1] / lado)))
        if not e.g_historico or e.g_historico[-1] != celula:
            e.g_historico = (e.g_historico + [celula])[-GRADE_JANELA_VAIVEM:]
            if e.g_historico.count(celula) >= GRADE_REPETICOES_VAIVEM and e.g_alvo is not None:
                e.g_falhas_alvo = 3
                e.g_historico = []
        # chegou à célula do alvo sem trocar de nível: item pego (ou não pegável); não volta a ele
        if e.g_alvo is not None and abs(e.g_alvo[0] - e.g_pos[0]) < 0.5 * lado \
                and abs(e.g_alvo[1] - e.g_pos[1]) < 0.5 * lado:
            e.g_bloqueados.append(e.g_alvo)
            e.g_alvo, e.g_falhas_alvo = None, 0
        if e.g_falhas_alvo >= 3 and e.g_alvo is not None:     # alvo inalcançável: desiste dele
            e.g_bloqueados.append(e.g_alvo)
            e.g_alvo, e.g_falhas_alvo = None, 0
        for bx, by in e.g_bloqueados:
            item &= ~((np.abs(gx - bx) < 0.5 * lado) & (np.abs(gy - by) < 0.5 * lado))
        custo = np.where(parede, np.inf, np.where(chao | item, 1.0, GRADE_CUSTO_DESCONHECIDO))
        custo[al, ac] = 1.0
        dist, primeira = caminhos(custo, (al, ac))
        nota = np.where(item & np.isfinite(dist) & (primeira >= 0), dist + GRADE_PENALIDADE_SAIDA * saida, np.inf)
        nomes = ("cima", "baixo", "esquerda", "direita")
        # compromisso: mantém o alvo atual enquanto alcançável, salvo item bem mais perto; perto do
        # avatar a detecção pisca (o próprio avatar suja as vizinhas), então lá o alvo vale sem ser item
        if e.g_alvo is not None:
            l0 = int(np.argmin(np.abs(g["cy"] - e.g_alvo[1])))
            c0 = int(np.argmin(np.abs(g["cx"] - e.g_alvo[0])))
            perto_alvo = abs(g["cy"][l0] - e.g_alvo[1]) < 0.5 * lado and abs(g["cx"][c0] - e.g_alvo[0]) < 0.5 * lado
            if perto_alvo and np.isfinite(dist[l0, c0]) and primeira[l0, c0] >= 0 \
                    and (item[l0, c0] or dist[l0, c0] <= 2.0):
                atual_nota = dist[l0, c0] + GRADE_PENALIDADE_SAIDA * saida[l0, c0]
                if not np.isfinite(nota).any() or np.min(nota) > atual_nota - GRADE_GANHO_TROCA:
                    nota = np.full(nota.shape, np.inf)
                    nota[l0, c0] = atual_nota
        if np.isfinite(nota).any():
            l, c = np.unravel_index(int(np.argmin(nota)), nota.shape)
            alvo = (float(gx[l, c]), float(gy[l, c]))
            if e.g_alvo is None or np.hypot(alvo[0] - e.g_alvo[0], alvo[1] - e.g_alvo[1]) > 1.5 * lado:
                e.g_falhas_alvo = 0
                e.g_alvo = alvo
            # mesmo alvo: mantém a posição memorizada (não deriva célula a célula)
            direcao = nomes[int(primeira[l, c])]
            motivo = "grade_saida" if saida[l, c] else "grade_item"
        else:                                      # nada à vista: explora, mantendo a direção
            e.g_alvo = None
            livres = [d for d in direcoes if 0 <= al + VETOR[d][1] < nlin and 0 <= ac + VETOR[d][0] < ncol
                      and not parede[al + VETOR[d][1], ac + VETOR[d][0]]] or direcoes
            if e.direcao not in livres or e.rng.random() < 0.2:
                opcoes = [d for d in livres if d != OPOSTA.get(e.direcao)] or livres
                e.direcao = e.rng.choice(opcoes)
            direcao = e.direcao
            motivo = "grade_explorar"
        dl, dc = VETOR[direcao][1], VETOR[direcao][0]
        destino = None
        if 0 <= al + dl < nlin and 0 <= ac + dc < ncol:
            destino = (g["basico"][al + dl, ac + dc], g["padrao"][al + dl, ac + dc], bool(item[al + dl, ac + dc]))
        acao = self._grade_enviar(e, t, "mover", direcao, rgb, rotulos, atual, destino)
        alvo_lc = [int(v) for v in np.unravel_index(int(np.argmin(nota)), nota.shape)] if e.g_alvo else None
        acao.meta.update({"m": motivo, "av": [int(al), int(ac)], "alvo": alvo_lc,
                          "dist": float(np.min(nota)) if e.g_alvo else None, "res": e.g_resultado,
                          "itens": int(item.sum()), "par": int(parede.sum()), "chao": int(chao.sum()),
                          "lado": round(lado, 2)})
        return acao

    @staticmethod
    def _unicidade_suave(e: EstadoJogo, g: dict[str, Any], lado: float) -> np.ndarray:
        """Unicidade de cada célula em média móvel ao longo dos quadros do nível.

        A unicidade de uma célula de chão com detritos oscila de um quadro para
        outro (alinhamento da grade, compressão JPEG) e às vezes passa do
        limiar; a média por célula absoluta (posição na tela / lado) separa
        esse ruído dos itens, que ficam altos de forma estável.
        """
        bruta = unicidade(g["padrao"])
        m = e.g_unicidade
        kx = np.clip(np.rint(g["cx"] / lado).astype(int), 0, m.shape[1] - 1)
        ky = np.clip(np.rint(g["cy"] / lado).astype(int), 0, m.shape[0] - 1)
        anterior = m[np.ix_(ky, kx)]
        suave = np.where(np.isnan(anterior), bruta,
                         (1 - GRADE_ALFA_UNICO) * anterior + GRADE_ALFA_UNICO * bruta)
        m[np.ix_(ky, kx)] = suave
        return suave

    def _grade_enviar(self, e: EstadoJogo, t: float, tipo: str, direcao_ou_tecla: str, rgb: np.ndarray,
                      rotulos: np.ndarray, atual: np.ndarray,
                      destino: tuple[np.ndarray, np.ndarray, bool] | None) -> Action:
        """Envia um toque e guarda o quadro de antes, para avaliar o efeito."""
        tecla = e.perfil.movimento[direcao_ou_tecla] if tipo == "mover" else direcao_ou_tecla
        e.g_pendente = {"tipo": tipo, "direcao": direcao_ou_tecla, "t": t, "rgb": rgb.astype(np.int16),
                        "rotulos": rotulos, "cinza": atual, "destino": destino}
        e.g_ultima_s = t
        acao = self._enviar(e, t, Action("press_key", {"key": tecla, "hold_ms": 80}), 0.05, "grade")
        return acao

    @staticmethod
    def _grade_resultado(e: EstadoJogo, p: dict[str, Any], rgb: np.ndarray, rotulos: np.ndarray,
                         atual: np.ndarray, mudados: int) -> None:
        """Interpreta o efeito do último toque: andou, bateu, trocou de nível ou nada mudou."""
        e.g_sem_mudanca = e.g_sem_mudanca + 1 if mudados <= 2 else 0
        destino = p["destino"]
        if pixels_mudados(atual, p["cinza"]) > 0.35 * atual.size:      # nível novo (ou recomeço)
            if p["tipo"] == "mover" and destino is not None and destino[2]:
                e.g_saidas.append(destino[1])
            e.g_niveis += 1
            e.g_bloqueados, e.g_alvo, e.g_falhas_alvo = [], None, 0
            e.g_unicidade[:] = np.nan
            e.g_historico, e.g_dirs_falhas, e.g_sem_andar = [], set(), 0
            if p["rgb"].shape != rgb.shape:                # outra escala: célula e avatar a reaprender
                e.g_rotulo, e.g_lado, e.g_pos, e.g_votos, e.g_sondas = None, None, None, {}, 0
            if e.g_rotulo is not None and e.g_lado is not None:
                e.g_pos = localizar_cor(rotulos, e.g_rotulo, None, 0.75 * e.g_lado)
            print(f"[agent {VERSAO}] grade: nível/tela nova ({e.g_niveis}) após {p['tipo']} "
                  f"{p['direcao']}; saídas conhecidas {len(e.g_saidas)}", flush=True)
            return
        if p["tipo"] != "mover":
            return
        u = VETOR[p["direcao"]]
        if e.g_rotulo is None or e.g_lado is None:                       # sondagem
            r = deslocamento_por_cor(p["rotulos"], rotulos, u, int(0.2 * max(rotulos.shape)))
            if r is not None:
                rotulo, s, _, centro = r
                votos = e.g_votos.setdefault(rotulo, [])
                votos.append(s)
                if len(votos) >= 2 and max(votos[-2:]) - min(votos[-2:]) <= 2:
                    e.g_rotulo, e.g_lado = rotulo, float(np.mean(votos[-2:]))
                    e.g_pos = localizar_cor(rotulos, rotulo, centro, 0.75 * e.g_lado) or centro
                    print(f"[agent {VERSAO}] grade: avatar cor {CLASSES_COR[rotulo - 1]}, célula "
                          f"{e.g_lado:.1f} px (quadro {rotulos.shape[1]}x{rotulos.shape[0]})", flush=True)
            return
        lado = e.g_lado
        if e.g_pos is None:
            return
        novo = localizar_cor(rotulos, e.g_rotulo, e.g_pos, 1.5 * lado)
        if novo is None:
            e.g_pos = None
            return
        andou = (novo[0] - e.g_pos[0]) * u[0] + (novo[1] - e.g_pos[1]) * u[1]
        e.g_resultado = f"{p['direcao'][:3]} {andou / lado:+.2f} m{mudados}"
        e.g_sem_andar = 0 if andou > 0.5 * lado else e.g_sem_andar + 1
        if andou > 0.5 * lado:
            e.g_dirs_falhas = set()
        else:
            e.g_dirs_falhas.add(p["direcao"])
        if andou > 0.5 * lado:
            if 0.7 * lado < andou < 1.3 * lado:
                e.g_lado = 0.9 * lado + 0.1 * andou
            try:                                   # a célula deixada para trás é chão
                g = celulas_grade(rgb, rotulos, novo[0], novo[1], e.g_lado)
                l, c = g["avatar"][0] - u[1], g["avatar"][1] - u[0]
                if 0 <= l < g["basico"].shape[0] and 0 <= c < g["basico"].shape[1]:
                    e.g_chaos = (e.g_chaos + [g["basico"][l, c]])[-60:]
            except ValueError:
                pass
        elif destino is not None:                  # não andou (com ou sem turno gasto): bateu
            e.g_falhas_alvo += 1
            if not destino[2]:
                e.g_paredes = (e.g_paredes + [destino[0]])[-60:]
        e.g_pos = novo

    def _turnos(self, e: EstadoJogo, t: float, atual: np.ndarray,
                anterior: np.ndarray | None) -> Action:
        """Um toque por vez; mantém a direção alguns passos e evita voltar para trás."""
        if e.passos_direcao <= 0:
            opcoes = [d for d in OPOSTA if d != OPOSTA[e.direcao]]
            e.direcao = e.rng.choice(opcoes)
            e.passos_direcao = e.rng.randint(2, 6)
        e.passos_direcao -= 1
        tecla = e.perfil.movimento[e.direcao]
        return self._enviar(e, t, Action("press_key", {"key": tecla, "hold_ms": 80}), 0.35, "turnos")

    def _tempo_real(self, e: EstadoJogo, t: float, atual: np.ndarray,
                    anterior: np.ndarray | None) -> Action:
        """Segura teclas de movimento; mira no que se mexe e atira, se o mouse for usado."""
        p = e.perfil
        direcoes = [e.rng.choice(list(OPOSTA))]
        if e.rng.random() < 0.4:            # diagonal
            outra = e.rng.choice([d for d in OPOSTA if d not in (direcoes[0], OPOSTA[direcoes[0]])])
            direcoes.append(outra)
        teclas = [p.movimento[d] for d in direcoes if d in p.movimento]
        if p.acao and e.rng.random() < 0.25:
            teclas.append(e.rng.choice(p.acao))
        duracao_ms = e.rng.randint(300, 800)
        passo: dict[str, Any] = {"keys": teclas, "duration_ms": duracao_ms}
        if p.mira or p.tiro_segurado:
            alvo = alvo_em_movimento(atual, anterior, e.rng)
            if alvo is not None:
                e.alvo = alvo
            passo.update(e.ponto(*e.alvo))
            if p.tiro_segurado:
                passo["buttons"] = ["left"]
            passos = [passo]
        elif p.mouse_jogo and e.rng.random() < 0.2:
            alvo = e.ponto(e.rng.uniform(0.1, 0.9), e.rng.uniform(0.1, 0.85))
            passos = [{**passo, **alvo, "buttons": ["left"], "duration_ms": 100},
                      {"keys": teclas, **alvo, "duration_ms": max(1, duracao_ms - 100)}]
        else:
            passos = [passo]
        if p.mira and not p.tiro_segurado:   # mira mas atira com clique: um clique por decisão
            passos = [{**passos[0], "buttons": ["left"], "duration_ms": 100},
                      {**passos[0], "duration_ms": max(1, duracao_ms - 100)}]
            passos[1].pop("buttons", None)
        espera = max(0.2, duracao_ms / 1000 - 0.1)
        return self._enviar(e, t, Action("sequence", {"steps": passos}), espera, "tempo_real")

    def _mouse(self, e: EstadoJogo, t: float, atual: np.ndarray,
               anterior: np.ndarray | None) -> Action:
        """Jogos de mouse: cliques na área de jogo e passar-o-mouse + tecla de ação."""
        p = e.perfil
        alvo = e.ponto(e.rng.uniform(0.08, 0.92), e.rng.uniform(0.08, 0.85))
        sorteio = e.rng.random()
        if p.acao and sorteio < 0.3:
            tecla = e.rng.choice(p.acao)
            acao = Action("sequence", {"steps": [
                {**alvo, "duration_ms": 100},
                {**alvo, "keys": [tecla], "duration_ms": 100},
                {**alvo, "duration_ms": 0}]})
        elif p.clique_direito and not p.mover_arriscado and sorteio < 0.4:
            # se o clique direito move o que precisa sobreviver, mover ao acaso só
            # arrisca (ex.: levar a peça para fora da defesa); nesse caso não move
            acao = Action("click", {**alvo, "button": "right"})
        else:
            acao = Action("click", alvo)
        return self._enviar(e, t, acao, 0.4, "mouse")
