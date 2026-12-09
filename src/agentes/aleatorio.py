"""Agente aleatório genérico: baseline de referência para o GGA.

Substitui o agente ``random`` embutido no harness, que não vem no dataset
(os baselines ficam em ``agents/``, ausente). Não usa ``game_id``, ``title``
nem ``genre``: escolhe ações ao acaso num conjunto fixo de teclas comuns e
em posições aleatórias do viewport, servindo para qualquer jogo.

Política, a cada decisão (200 ms):
    50 %  segura 1 ou 2 teclas por 200 a 1000 ms (``sequence``) e solta;
    30 %  clica numa posição aleatória (10 % desses com o botão direito);
    20 %  move o ponteiro para uma posição aleatória.

O gerador é reiniciado com a mesma semente a cada jogo novo, então a
sequência de escolhas é reprodutível por jogo (o resultado ainda varia,
porque os jogos têm aleatoriedade e tempo real).

Auto-contido: só depende de ``gga.protocol`` e da biblioteca padrão, como
um ``agent.py`` de submissão.
"""
from __future__ import annotations

import random

from gga.protocol import Action, Observation, ToolSpec

SEMENTE = 42
TECLAS = (
    "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight",
    "w", "a", "s", "d", "q", "e", "r",
    "Space", "Enter",
)
REINICIOS = ("reload", "relaunch")   # códigos de dropped: o jogo voltou ao início


class Agent:
    """Agente aleatório; um único objeto joga todos os jogos em sequência."""

    def __init__(self) -> None:
        self.ultimo_elapsed = float("inf")
        self.rng = random.Random(SEMENTE)
        self.jogos = 0
        self.max_x = self.max_y = 0

    def _novo_jogo(self, tools: list[ToolSpec]) -> None:
        """Reinicia o estado por jogo e lê os limites do viewport do esquema de ``click``."""
        self.rng = random.Random(SEMENTE)
        self.jogos += 1
        props = next(t for t in tools if t.name == "click").parameters["properties"]
        self.max_x = int(props["x"]["maximum"])
        self.max_y = int(props["y"]["maximum"])

    def _posicao(self) -> dict[str, int]:
        """Coordenadas aleatórias dentro do viewport."""
        return {"x": self.rng.randint(0, self.max_x), "y": self.rng.randint(0, self.max_y)}

    def step(self, obs: Observation, tools: list[ToolSpec]) -> Action:
        """Escolhe uma ação aleatória; reinicia o estado ao detectar jogo novo ou reinício."""
        jogo_novo = obs.elapsed_s < self.ultimo_elapsed or (
            obs.elapsed_s == self.ultimo_elapsed and not obs.last_action)
        reiniciou = any(d.get("code") in REINICIOS
                        for d in (obs.last_action or {}).get("dropped", []))
        if jogo_novo or reiniciou or self.max_x == 0:
            self._novo_jogo(tools)
        self.ultimo_elapsed = obs.elapsed_s

        sorteio = self.rng.random()
        if sorteio < 0.5:
            teclas = self.rng.sample(TECLAS, self.rng.choice((1, 2)))
            duracao = self.rng.randint(200, 1000)
            return Action("sequence", {"steps": [
                {"keys": teclas, "duration_ms": duracao},
                {"keys": [], "duration_ms": 0},
            ]})
        if sorteio < 0.8:
            botao = "right" if self.rng.random() < 0.1 else "left"
            return Action("click", {**self._posicao(), "button": botao})
        return Action("move", self._posicao())
