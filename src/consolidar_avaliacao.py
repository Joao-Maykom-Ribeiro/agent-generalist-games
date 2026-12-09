"""Consolida as leituras de OCR em pontuação normalizada por agente, como no placar.

Lê os ``episodios.csv`` gerados por ``src/ocr_placar.py`` (uma linha por
agente/episódio/jogo, com a pontuação bruta estimada), normaliza cada jogo com
a regra oficial (``gga.scoring.normalize`` e ``floor_of``, referências de
``games.json``) e agrega como o placar: **média simples entre os jogos**. Um
jogo sem leitura conta 0, como no placar; essas células são contadas à parte
porque podem ser falha do OCR, não do agente.

Saídas em ``data/processed/``:
- ``comparacao_por_jogo.csv``: agente x jogo, média ± desvio (bruto e normalizado);
- ``comparacao_por_episodio.csv``: média normalizada dos 4 jogos por agente e episódio;
- ``comparacao_resumo.csv``: por agente, média ± desvio entre episódios e diferença
  pareada (mesmo episódio = mesma salt) contra cada referência.

Uso, da raiz do projeto (venv do Windows):
    python -m src.consolidar_avaliacao data/processed/baseline_ocr data/processed/avaliacao_ocr
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
KIT = RAIZ / "data" / "raw" / "generalist-gaming-agent"
if str(KIT) not in sys.path:
    sys.path.insert(0, str(KIT))

from gga.scoring import floor_of, normalize  # noqa: E402

REFERENCIAS = ("template", "aleatorio")


def regras_de_pontuacao() -> dict[str, dict]:
    """``scoring`` de cada jogo público em games.json."""
    jogos = json.loads((KIT / "games.json").read_text(encoding="utf-8"))["games"]
    return {jogo: dados["scoring"] for jogo, dados in jogos.items()}


def carregar_episodios(diretorios: list[Path]) -> pd.DataFrame:
    """Junta os episodios.csv e normaliza cada pontuação com a regra oficial."""
    tabela = pd.concat([pd.read_csv(d / "episodios.csv") for d in diretorios], ignore_index=True)
    regras = regras_de_pontuacao()

    def normalizada(linha: pd.Series) -> float:
        if pd.isna(linha["pontuacao"]):
            return np.nan
        regra = regras[linha["jogo"]]
        return normalize(float(linha["pontuacao"]), float(regra["reference"]),
                         regra.get("direction", "maximize"), floor_of(regra))

    tabela["normalizado"] = tabela.apply(normalizada, axis=1)
    tabela["sem_leitura"] = tabela["pontuacao"].isna()
    tabela["normalizado_placar"] = tabela["normalizado"].fillna(0.0)     # regra do placar: sem nota = 0
    return tabela


def resumir(tabela: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Tabelas por jogo, por episódio e o resumo por agente com diferenças pareadas."""
    por_jogo = (tabela.groupby(["agente", "jogo"])
                .agg(episodios=("episodio", "nunique"),
                     bruto_media=("pontuacao", "mean"), bruto_desvio=("pontuacao", "std"),
                     norm_media=("normalizado_placar", "mean"), norm_desvio=("normalizado_placar", "std"),
                     sem_leitura=("sem_leitura", "sum"),
                     game_s_media=("game_s", "mean"), speed_media=("speed", "mean"))
                .reset_index())
    n_jogos = tabela["jogo"].nunique()
    por_episodio = (tabela.groupby(["agente", "episodio"])
                    .agg(media_normalizada=("normalizado_placar", "mean"), jogos=("jogo", "nunique"),
                         sem_leitura=("sem_leitura", "sum"))
                    .reset_index())
    incompletos = por_episodio[por_episodio["jogos"] < n_jogos]
    if len(incompletos):
        print(f"aviso: episódios sem todos os {n_jogos} jogos:\n{incompletos}")
    largo = por_episodio.pivot(index="episodio", columns="agente", values="media_normalizada")
    linhas = []
    for agente in largo.columns:
        valores = largo[agente].dropna()
        linha = {"agente": agente, "episodios": len(valores), "media": valores.mean(),
                 "desvio": valores.std(ddof=1) if len(valores) > 1 else np.nan}
        for ref in REFERENCIAS:
            if ref in largo.columns and ref != agente:
                diferenca = (largo[agente] - largo[ref]).dropna()
                linha[f"dif_vs_{ref}"] = diferenca.mean()
                linha[f"dif_vs_{ref}_desvio"] = diferenca.std(ddof=1) if len(diferenca) > 1 else np.nan
                linha[f"melhor_que_{ref}_em"] = f"{int((diferenca > 0).sum())}/{len(diferenca)}"
        linhas.append(linha)
    resumo = pd.DataFrame(linhas).sort_values("media", ascending=False)
    return por_jogo, por_episodio, resumo


def main() -> None:
    """Gera as três tabelas e imprime o resumo."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("diretorios", type=Path, nargs="+", help="saídas do ocr_placar.py")
    parser.add_argument("--saida", type=Path, default=RAIZ / "data" / "processed")
    args = parser.parse_args()
    por_jogo, por_episodio, resumo = resumir(carregar_episodios(args.diretorios))
    args.saida.mkdir(parents=True, exist_ok=True)
    por_jogo.to_csv(args.saida / "comparacao_por_jogo.csv", index=False)
    por_episodio.to_csv(args.saida / "comparacao_por_episodio.csv", index=False)
    resumo.to_csv(args.saida / "comparacao_resumo.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.precision", 3):
        print(por_jogo.to_string(index=False))
        print()
        print(resumo.to_string(index=False))


if __name__ == "__main__":
    main()
