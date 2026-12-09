"""Checagens obrigatórias antes de submeter um agente (ver CLAUDE.md, "Validação").

Uso, da raiz do projeto (Python do Windows ou do WSL):

    python -m src.validacao src/agent.py
    python -m src.validacao src/agent.py --quadros data/interim/runs/baseline/aleatorio/ep1

Sem ``--quadros`` usa só observações sintéticas. Com ``--quadros``, toca os
quadros salvos (``<jogo>/frames/*.jpg``) de uma execução com ``--frames``
como se fossem um episódio, com o ``description``/``controls`` de
``games.json``, e mede a latência do ``step`` em imagens reais.
Cobre os itens 1, 2, 3, 5 e 6; o item 4 (sem exceções nas execuções reais)
é checado por :func:`checar_logs_execucao` sobre um diretório de execução.
"""
from __future__ import annotations

import argparse
import importlib.util
import io
import json
import re
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Any, Iterator

import numpy as np
from PIL import Image

RAIZ = Path(__file__).resolve().parents[1]
KIT = RAIZ / "data" / "raw" / "generalist-gaming-agent"
if str(KIT) not in sys.path:
    sys.path.insert(0, str(KIT))

from gga.protocol import MAX_KEYS, Action, Observation, tools, validate  # noqa: E402

CAMPOS_PROIBIDOS = ("game_id", "title", "genre")
INFO_PADRAO = {"fps": 20, "grid_frames": 4, "watchdog_frames": 200, "max_keys": MAX_KEYS,
               "max_steps": 200}


def carregar_agente(caminho: Path) -> ModuleType:
    """Importa o ``agent.py`` como módulo isolado (igual ao harness: pelo caminho do arquivo)."""
    spec = importlib.util.spec_from_file_location("agente_validado", caminho)
    assert spec and spec.loader, f"não consegui carregar {caminho}"
    modulo = importlib.util.module_from_spec(spec)
    sys.modules["agente_validado"] = modulo     # como gga/agent_worker.py (dataclasses precisa)
    spec.loader.exec_module(modulo)
    assert hasattr(modulo, "Agent"), f"{caminho} não define class Agent"
    return modulo


def jpeg_sintetico(largura: int, altura: int, semente: int) -> bytes:
    """Um quadro JPEG aleatório (ruído com blocos), para testes sem jogo."""
    rng = np.random.default_rng(semente)
    base = rng.integers(0, 255, (altura // 16 + 1, largura // 16 + 1, 3), dtype=np.uint8)
    imagem = np.kron(base, np.ones((16, 16, 1), dtype=np.uint8))[:altura, :largura]
    buffer = io.BytesIO()
    Image.fromarray(imagem).save(buffer, format="JPEG", quality=80)
    return buffer.getvalue()


def checar_acao(acao: Any, largura: int, altura: int) -> None:
    """Item 2: a ação passa pela mesma validação do harness e é JSON puro."""
    assert isinstance(acao, Action), f"step devolveu {type(acao).__name__}, não Action"
    validate(acao.tool, acao.params, largura, altura)      # ferramenta, teclas, limites, durações
    for nome, valor in (("params", acao.params), ("meta", acao.meta)):
        texto = json.dumps(valor, allow_nan=False)
        assert json.loads(texto) == valor, f"{nome} muda ao passar por JSON: {valor!r}"
    if acao.tool == "sequence":
        for passo in acao.params["steps"]:
            assert len(passo.get("keys", [])) <= MAX_KEYS, f"mais de {MAX_KEYS} teclas: {passo}"
    if acao.tool == "hold_keys":
        assert len(acao.params["keys"]) <= MAX_KEYS


class Cronometro:
    """Item 3: guarda as latências de ``step`` e resume média, p95 e máximo."""

    def __init__(self) -> None:
        self.ms: list[float] = []

    def medir(self, agente: Any, obs: Observation, ferramentas: list) -> Action:
        """Chama ``step`` medindo o tempo."""
        inicio = time.perf_counter()
        acao = agente.step(obs, ferramentas)
        self.ms.append((time.perf_counter() - inicio) * 1000)
        return acao

    def resumo(self) -> dict[str, float]:
        """Média, p95 e máximo, em ms (o primeiro passo de cada jogo entra)."""
        a = np.array(self.ms)
        return {"n": int(a.size), "media_ms": float(a.mean()), "p95_ms": float(np.percentile(a, 95)),
                "max_ms": float(a.max())}


def episodio_sintetico(info: dict[str, Any], passos: int, semente: int,
                       inicio_s: float = 0.2) -> Iterator[Observation]:
    """Observações sintéticas de um jogo: quadros alternando entre poucos padrões."""
    quadros = [jpeg_sintetico(info["width"], info["height"], semente + k) for k in range(3)]
    ultima: dict[str, Any] = {}
    for i in range(passos):
        t = inicio_s + 0.2 * i
        yield Observation(image=quadros[(i // 5) % 3], elapsed_s=t,
                          info={**info, "remaining_s": 600 - t}, last_action=ultima,
                          frame=round(t * 20))
        ultima = {"tool": "skip", "ok": True, "error": None}


def checar_contrato_e_acoes(modulo: ModuleType, cronometro: Cronometro) -> Any:
    """Itens 1, 2 e 5 com observações sintéticas: construção, ações válidas e troca de jogo."""
    agente = modulo.Agent()
    jogos = [
        {"width": 1600, "height": 1000, "description": "Survive.",
         "controls": "Click Play to start. Use WASD or arrow keys to fly, move the mouse to aim, "
                     "and hold the left mouse button to fire continuously."},
        {"width": 640, "height": 640, "description": "Stay on the line.",
         "controls": "Press Space to start, and again after dying; use the arrow keys to steer."},
        {"width": 1600, "height": 900, "description": "Build and defend.",
         "controls": "Click PLAY. Left-click a block to dig it; right-click to move. Hover a spot "
                     "and press Q, W, E or R to build. Arrow keys scroll."},
        {"width": 800, "height": 600, "description": "A turn-based dungeon.",
         "controls": "Press any key to begin; arrow keys for one grid step per press. Press R to restart."},
        {"width": 1024, "height": 768, "description": "", "controls": ""},       # sem pistas
    ]
    for k, info in enumerate(jogos):
        info = {**INFO_PADRAO, **info}
        ferramentas = tools(info["width"], info["height"])
        for obs in episodio_sintetico(info, 150, semente=10 * k):
            checar_acao(cronometro.medir(agente, obs, ferramentas), info["width"], info["height"])
        assert getattr(agente, "estado", None) is not None
        if hasattr(agente, "estado"):        # item 5: o estado é do jogo atual
            assert agente.estado.largura == info["width"], "estado do jogo anterior não foi reiniciado"
    # reload no meio do jogo: o estado tem de ser recriado
    info = {**INFO_PADRAO, **jogos[1]}
    ferramentas = tools(info["width"], info["height"])
    obs = next(episodio_sintetico(info, 1, semente=99, inicio_s=50.0))
    agente.step(obs, ferramentas)
    antes = agente.estado
    obs.elapsed_s += 0.2
    obs.last_action = {"tool": "skip", "ok": True, "dropped": [{"tool": None, "code": "reload",
                                                                "reason": "..."}]}
    checar_acao(agente.step(obs, ferramentas), info["width"], info["height"])
    assert agente.estado is not antes, "reload não reiniciou o estado do jogo"
    return agente


def checar_generalizacao(caminho: Path) -> None:
    """Item 6: o código não lê game_id/title/genre nem cita jogos públicos pelo nome."""
    codigo = caminho.read_text(encoding="utf-8")
    for campo in CAMPOS_PROIBIDOS:
        assert not re.search(rf"info\s*(\.get\(|\[)\s*['\"]{campo}['\"]", codigo), \
            f"o agente lê obs.info[{campo!r}]"
    jogos = json.loads((KIT / "games.json").read_text(encoding="utf-8"))["games"]
    for nome in jogos:
        assert nome not in codigo and nome.replace("_", " ") not in codigo.lower(), \
            f"o agente cita o jogo público {nome!r}"


def quadros_reais(diretorio: Path, max_passos: int) -> Iterator[tuple[str, dict[str, Any], Observation]]:
    """Reproduz os quadros salvos de cada jogo de uma execução como observações (sem game_id)."""
    jogos = json.loads((KIT / "games.json").read_text(encoding="utf-8"))
    padrao = jogos["default_viewport"]
    for pasta in sorted(p for p in diretorio.iterdir() if (p / "frames").is_dir()):
        cfg = jogos["games"].get(pasta.name, {})
        largura, altura = cfg.get("viewport", padrao)
        info = {**INFO_PADRAO, "width": largura, "height": altura,
                "description": cfg.get("description", ""), "controls": cfg.get("controls", "")}
        ultima: dict[str, Any] = {}
        for i, arquivo in enumerate(sorted((pasta / "frames").glob("*.jpg"))[:max_passos]):
            t = 0.2 * (i + 1)
            yield pasta.name, info, Observation(image=arquivo.read_bytes(), elapsed_s=t,
                                                info={**info, "remaining_s": 600 - t},
                                                last_action=ultima, frame=round(t * 20))
            ultima = {"tool": "skip", "ok": True, "error": None}


def checar_logs_execucao(diretorio: Path) -> dict[str, int]:
    """Item 4: conta exceções/avisos do agente numa execução real (agent.log e steps.jsonl)."""
    contagem = {"erros_agent_log": 0, "notices": 0, "recusadas": 0}
    log = diretorio / "agent.log"
    if log.exists():
        texto = log.read_text(encoding="utf-8", errors="replace")
        contagem["erros_agent_log"] = texto.count("Traceback") + texto.count("erro em step")
    for passos in diretorio.glob("*/steps.jsonl"):
        for linha in passos.read_text(encoding="utf-8").splitlines():
            registro = json.loads(linha)
            contagem["recusadas"] += registro.get("ok") is False
            contagem["notices"] += bool((registro.get("last_action") or {}).get("notice"))
    return contagem


def main() -> None:
    """Roda as checagens e imprime um resumo; levanta AssertionError na primeira falha."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("agente", type=Path)
    parser.add_argument("--quadros", type=Path, help="execução com --frames para medir em imagens reais")
    parser.add_argument("--max-passos", type=int, default=600)
    args = parser.parse_args()

    modulo = carregar_agente(args.agente)
    cronometro = Cronometro()
    checar_contrato_e_acoes(modulo, cronometro)
    print("contrato, ações e troca de jogo: ok;", "latência sintética:", cronometro.resumo())
    checar_generalizacao(args.agente)
    print("generalização (sem game_id/title/genre nem nomes de jogos): ok")

    if args.quadros:
        agente = modulo.Agent()
        por_jogo: dict[str, Cronometro] = {}
        ferramentas_cache: dict[tuple[int, int], list] = {}
        for jogo, info, obs in quadros_reais(args.quadros, args.max_passos):
            chave = (info["width"], info["height"])
            ferramentas = ferramentas_cache.setdefault(chave, tools(*chave))
            acao = por_jogo.setdefault(jogo, Cronometro()).medir(agente, obs, ferramentas)
            checar_acao(acao, *chave)
        for jogo, c in por_jogo.items():
            r = c.resumo()
            print(f"latência {jogo}: média {r['media_ms']:.1f} ms, p95 {r['p95_ms']:.1f} ms, "
                  f"máx {r['max_ms']:.1f} ms (n={r['n']})")
            assert r["p95_ms"] < 100, f"{jogo}: p95 de {r['p95_ms']:.0f} ms não cabe folgado em 200 ms"
            assert r["max_ms"] < 5000, f"{jogo}: passo de {r['max_ms']:.0f} ms"
    print("validação concluída")


if __name__ == "__main__":
    main()
