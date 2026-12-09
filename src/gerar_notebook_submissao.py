"""Gera o notebook de submissão do Kaggle (GGA) com um agent.py embutido.

O notebook grava o agent.py em /kaggle/working (onde o GGAInferenceServer o procura),
confere o sha256, acha o dataset da competição em /kaggle/input e chama
GGAInferenceServer().run(). Fora da reexecução de avaliação, run() só grava um
submission.parquet provisório, que é o que habilita o botão Submit; na reexecução
o gateway da competição joga os jogos ocultos com esse agente.

Uso (na raiz do projeto):
    .venv\\Scripts\\python.exe -m src.gerar_notebook_submissao \\
        data/interim/runs/avaliacao/agent_v0.3.py notebooks/90-submissao-kaggle-v0.3.ipynb --versao v0.3
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def _celula_codigo(fonte: str) -> dict:
    """Célula de código do nbformat 4 a partir de um texto."""
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": fonte.splitlines(keepends=True)}


def _celula_markdown(fonte: str) -> dict:
    """Célula Markdown do nbformat 4 a partir de um texto."""
    return {"cell_type": "markdown", "metadata": {}, "source": fonte.splitlines(keepends=True)}


def texto_agente(caminho_agente: Path) -> str:
    """Texto do agent.py como o %%writefile o grava: fins de linha LF e quebra final."""
    texto = caminho_agente.read_text(encoding="utf-8")   # converte CRLF em LF
    return texto if texto.endswith("\n") else texto + "\n"


def gerar_notebook(caminho_agente: Path, versao: str) -> dict:
    """Monta o notebook de submissão com o agent.py embutido.

    Args:
        caminho_agente: agent.py a embutir (deve importar só o que existe no Kaggle).
        versao: rótulo da versão, mostrado no notebook.

    Returns:
        O notebook como dicionário nbformat 4.
    """
    fonte_agente = texto_agente(caminho_agente)
    sha = hashlib.sha256(fonte_agente.encode("utf-8")).hexdigest()

    introducao = (
        f"# Generalist Gaming Agent: submissão {versao}\n\n"
        "Agente heurístico, sem modelo: lê `description`/`controls`, escolhe uma política "
        "(cores, turnos/grade, tempo real ou mouse) e decide em poucos ms por passo.\n\n"
        "1. A célula seguinte grava o `agent.py` em `/kaggle/working`.\n"
        "2. A outra confere o sha256 e sobe o `GGAInferenceServer`.\n\n"
        "Fora da avaliação, o servidor só grava um `submission.parquet` provisório, que "
        "habilita o Submit. A nota vem da reexecução do Kaggle nos jogos ocultos.\n"
    )
    celula_servidor = f'''import hashlib
import sys
from pathlib import Path

ESPERADO = "{sha}"
agente = Path("/kaggle/working/agent.py")
obtido = hashlib.sha256(agente.read_bytes()).hexdigest()
assert obtido == ESPERADO, f"agent.py diferente do esperado: {{obtido}}"

# Dataset da competição: a pasta que contém kaggle_evaluation/gga/gga_inference_server.py.
# Busca rasa (o servidor avisa para não varrer /kaggle/input inteiro).
candidatos = []
for padrao in ("*", "*/*", "*/*/*"):
    candidatos += Path("/kaggle/input").glob(f"{{padrao}}/kaggle_evaluation/gga/gga_inference_server.py")
assert candidatos, "Anexe o dataset da competição (Add Input) ao notebook."
raiz_dataset = candidatos[0].parents[2]
print("dataset:", raiz_dataset)
sys.path.insert(0, str(raiz_dataset))

from kaggle_evaluation.gga.gga_inference_server import GGAInferenceServer

servidor = GGAInferenceServer()
servidor.run()
'''
    return {
        "cells": [
            _celula_markdown(introducao),
            _celula_codigo("%%writefile /kaggle/working/agent.py\n" + fonte_agente),
            _celula_codigo(celula_servidor),
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    """Linha de comando: gera o .ipynb e imprime o sha256 do agente embutido."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("agente", type=Path)
    parser.add_argument("saida", type=Path)
    parser.add_argument("--versao", required=True)
    args = parser.parse_args()
    notebook = gerar_notebook(args.agente, args.versao)
    args.saida.parent.mkdir(parents=True, exist_ok=True)
    args.saida.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
    sha = hashlib.sha256(texto_agente(args.agente).encode("utf-8")).hexdigest()
    print(f"{args.saida}  (agente {args.agente}, sha256 {sha[:16]})")


if __name__ == "__main__":
    main()
