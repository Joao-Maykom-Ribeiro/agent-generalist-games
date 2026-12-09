"""Ambiente sintético para testar a política por cores do agente sem navegador.

Não substitui o runner: serve para depurar, em ciclo fechado e em segundos,
o mecanismo genérico de ``src/agent.py`` (achar o avatar pelas teclas,
prever objetos e planejar). O jogo imita a temporização do harness (20 fps,
uma decisão a cada 4 quadros, a ação vale no ponto seguinte da grade e o
quadro é desenhado antes das entradas aplicadas nele) e um jogo do tipo
"fique na linha verde, pegue azuis, evite laranjas", com o avatar que muda de
cor com a vida. A pontuação daqui **não** prevê a pontuação real.

Uso, da raiz do projeto:

    python -m src.ambiente_teste --agente src/agent.py --minutos 2 --episodios 3
"""
from __future__ import annotations

import argparse
import io
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

RAIZ = Path(__file__).resolve().parents[1]
KIT = RAIZ / "data" / "raw" / "generalist-gaming-agent"
if str(KIT) not in sys.path:
    sys.path.insert(0, str(KIT))

from gga.protocol import Observation, tools  # noqa: E402

from src.validacao import carregar_agente  # noqa: E402

FPS, GRADE, TICKS_POR_QUADRO = 20, 4, 3            # 60 ticks/s de lógica, como muitos jogos
TELA, CAMPO, MARGEM = 640, 512, 64
COR_FUNDO, COR_MARGEM = (255, 222, 173), (255, 255, 255)
COR_LINHA, COR_LINHA_FORA = (154, 205, 50), (106, 90, 205)
COR_OBST, COR_POCAO = (255, 165, 0), (30, 144, 255)
INFO = {"description": "Stay on the green line to preserve health, collect blue healing squares, "
                       "and avoid orange squares. Score is time spent on the line.",
        "controls": "Press Space to start, and again after dying; use the arrow keys to steer.",
        "width": TELA, "height": TELA, "fps": FPS, "grid_frames": GRADE, "watchdog_frames": 200,
        "max_keys": 8, "max_steps": 200}
SETAS = {"ArrowLeft": (-1, 0), "ArrowRight": (1, 0), "ArrowUp": (0, -1), "ArrowDown": (0, 1)}


class JogoLinha:
    """Lógica mínima do jogo de teste (coordenadas do campo 512x512)."""

    def __init__(self, semente: int) -> None:
        self.rng = np.random.default_rng(semente)
        self.jogando = False
        self.tentativas: list[int] = []
        self.ticks_na_linha_total = 0

    def comecar(self) -> None:
        """Nova tentativa."""
        self.jogando, self.pontos, self.vida, self.velocidade = True, 0, 32.0, 4.0
        self.px, self.py = CAMPO / 2 - 16, CAMPO - 64
        self.obst = [self._novo(32, 2.5) for _ in range(5)]
        self.pocoes = [self._novo(16, 4) for _ in range(2)]

    def _novo(self, tam: int, frac: float) -> list[float]:
        lado = float(self.rng.integers(16, tam + 1)) if tam > 16 else 16.0
        x = float(self.rng.uniform(CAMPO / frac if frac > 3 else CAMPO / 4, CAMPO - CAMPO / 4))
        return [x, float(self.rng.uniform(-lado * 10, -lado)), lado, 1.0]

    def tick(self, teclas: set[str]) -> None:
        """Um tick de 1/60 s."""
        if not self.jogando:
            return
        self.velocidade *= 1.0001
        dx = sum(SETAS[k][0] for k in teclas if k in SETAS) * 4
        dy = sum(SETAS[k][1] for k in teclas if k in SETAS) * 4
        self.px = min(max(self.px + dx, 0), CAMPO - 32)
        self.py = min(max(self.py + dy, 0), CAMPO - 32)
        bateu = False
        for o in self.obst:
            o[1] += self.velocidade
            if o[1] > CAMPO + o[2]:
                o[:] = self._novo(32, 4)
            if self._colide(o):
                bateu = True
        for p in self.pocoes:
            p[1] += self.velocidade
            if p[1] > CAMPO + p[2]:
                p[:] = self._novo(16, 4)
            if p[3] and self._colide(p):
                self.vida, p[3] = min(32.0, self.vida + 8), 0.0
        if bateu:
            self.vida -= 1
        self.na_linha = self.px < CAMPO / 2 + 2.5 and self.px + 32 > CAMPO / 2 - 2.5
        if self.na_linha:
            self.pontos += 1
            self.ticks_na_linha_total += 1
        else:
            self.vida -= 0.2
        if self.vida <= 0:
            self.jogando = False
            self.tentativas.append(self.pontos // 10)

    def _colide(self, o: list[float]) -> bool:
        return (self.px < o[0] + o[2] and o[0] < self.px + 32
                and self.py < o[1] + o[2] and o[1] < self.py + 32)

    def desenhar(self) -> bytes:
        """O quadro atual em JPEG 640x640."""
        img = np.empty((TELA, TELA, 3), dtype=np.uint8)
        img[:] = COR_MARGEM
        campo = img[MARGEM:MARGEM + CAMPO, MARGEM:MARGEM + CAMPO]
        campo[:] = COR_FUNDO
        if self.jogando:
            cor = COR_LINHA if getattr(self, "na_linha", True) else COR_LINHA_FORA
            campo[:, int(CAMPO / 2 - 2.5):int(CAMPO / 2 + 2.5)] = cor
            for lista, c in ((self.obst, COR_OBST), (self.pocoes, COR_POCAO)):
                for x, y, lado, visivel in lista:
                    if visivel:
                        y0, y1 = int(max(y, 0)), int(min(y + lado, CAMPO))
                        if y1 > y0:
                            campo[y0:y1, int(x):int(x + lado)] = c
            x, y = int(self.px), int(self.py)
            campo[y:y + 32, x:x + 32] = (0, 0, 0)
            cheio = int(round(self.vida))
            campo[y + 32 - cheio:y + 32, x:x + 32] = COR_POCAO
        else:
            campo[200:240, 100:412] = (30, 144, 255)            # "press space to start"
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format="JPEG", quality=85)
        return buf.getvalue()


def programa_para_quadros(acao, inicio: int) -> list[tuple[int, int, set[str]]] | None:
    """Converte a ação em [(quadro inicial, quadro final, teclas)]; None = skip."""
    if acao.tool == "skip":
        return None
    if acao.tool == "press_key":
        dur = round(acao.params.get("hold_ms", 100) * FPS / 1000)
        return [(inicio, inicio + max(dur, 1), {acao.params["key"]})]
    if acao.tool == "sequence":
        prog, q = [], inicio
        for passo in acao.params["steps"]:
            dur = passo.get("duration_frames")
            if dur is None:
                dur = round(passo["duration_ms"] * FPS / 1000)
            prog.append((q, q + dur if dur else q + 10 ** 6 * (passo is acao.params["steps"][-1]),
                         set(passo.get("keys", []))))
            q += dur
        return prog
    return []                                           # outras ferramentas: soltam tudo


def rodar(caminho_agente: Path, minutos: float, semente: int) -> dict[str, float]:
    """Um episódio sintético; devolve pontuação e latência do agente."""
    agente = carregar_agente(caminho_agente).Agent()
    jogo = JogoLinha(semente)
    ferramentas = tools(TELA, TELA)
    programa: list[tuple[int, int, set[str]]] = []
    pendente = None
    latencias = []
    total_quadros = int(minutos * 60 * FPS)
    for quadro in range(GRADE, total_quadros, GRADE):
        imagem = jogo.desenhar()                      # desenhado antes das entradas deste ponto
        if pendente is not None:                      # a resposta anterior vale agora
            if pendente.tool == "press_key" and pendente.params["key"] in ("Space", " ") \
                    and not jogo.jogando:
                jogo.comecar()
            novo = programa_para_quadros(pendente, quadro)
            if novo is not None:
                programa = novo
        obs = Observation(image=imagem, elapsed_s=quadro / FPS,
                          info={**INFO, "remaining_s": (total_quadros - quadro) / FPS},
                          last_action={"tool": "x", "ok": True} if quadro > GRADE else {},
                          frame=quadro)
        t0 = time.perf_counter()
        pendente = agente.step(obs, ferramentas)
        latencias.append((time.perf_counter() - t0) * 1000)
        for q in range(quadro, quadro + GRADE):
            teclas = set().union(*[k for a, b, k in programa if a <= q < b]) if programa else set()
            if "Space" in teclas and not jogo.jogando:
                jogo.comecar()
            for _ in range(TICKS_POR_QUADRO):
                jogo.tick(teclas)
    if jogo.jogando:
        jogo.tentativas.append(jogo.pontos // 10)
    return {"melhor_tentativa": max(jogo.tentativas, default=0), "tentativas": len(jogo.tentativas),
            "segundos_na_linha": jogo.ticks_na_linha_total / 60,
            "latencia_media_ms": float(np.mean(latencias)), "latencia_p95_ms": float(np.percentile(latencias, 95))}


def main() -> None:
    """Roda episódios sintéticos e imprime média ± desvio."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--agente", type=Path, default=RAIZ / "src" / "agent.py")
    parser.add_argument("--minutos", type=float, default=2.0)
    parser.add_argument("--episodios", type=int, default=3)
    parser.add_argument("--rotulo", help="nome da versão do agente, para --saida")
    parser.add_argument("--saida", type=Path, help="CSV onde acrescentar uma linha por episódio")
    args = parser.parse_args()
    resultados = [rodar(args.agente, args.minutos, semente=42 + k) for k in range(args.episodios)]
    for chave in resultados[0]:
        valores = np.array([r[chave] for r in resultados], dtype=float)
        print(f"{chave}: {valores.mean():.1f} ± {valores.std():.1f}  {np.round(valores, 1).tolist()}")
    if args.saida:
        import csv
        import datetime as dt
        novo = not args.saida.exists()
        with args.saida.open("a", newline="", encoding="utf-8") as arquivo:
            escritor = csv.writer(arquivo)
            if novo:
                escritor.writerow(["data", "agente", "rotulo", "minutos", "semente", *resultados[0]])
            for k, r in enumerate(resultados):
                escritor.writerow([dt.date.today().isoformat(), args.agente.as_posix(),
                                   args.rotulo or args.agente.stem, args.minutos, 42 + k,
                                   *[round(v, 2) for v in r.values()]])


if __name__ == "__main__":
    main()
