# CLAUDE.md

Projeto para a competição Kaggle **Generalist Gaming Agent (GGA)**. O objetivo é escrever **um único agente** que joga vários jogos de navegador que ele não conhece: recebe frames (JPEG) e devolve ações de teclado e mouse. Trabalhe como um cientista de dados / engenheiro de ML sênior: experimentos reprodutíveis, comparações com baseline e decisões documentadas.

## A competição (resumo do kit em `data/raw/generalist-gaming-agent/`)

- **Contrato**: a submissão é um `agent.py` com `class Agent` e o método `step(self, obs: Observation, tools: list[ToolSpec]) -> Action` (tipos em `gga/protocol.py`, API 1.3). O template oficial está em `submission/agent.py`.
- **Um agente para todos os jogos**: `Agent()` é construído uma vez (carregue modelos no `__init__`) e recebe um jogo após o outro. Um novo jogo é detectado quando `obs.elapsed_s` volta para perto de 0; `obs.last_action["dropped"]` com código `reload`/`relaunch` indica que o jogo reiniciou. Reinicie o estado por jogo nesses casos.
- **Tempo real**: o jogo continua rodando enquanto o agente decide (20 fps, uma decisão a cada 4 frames = 200 ms). Quanto mais rápida a decisão, mais ações. Uma decisão pode levar no máximo 90 s; exceção em `step` vira `skip`.
- **Ações**: `click`, `move`, `drag`, `scroll`, `press_key`, `hold_keys`, `key_down`, `key_up`, `wait`, `sequence` (até 200 passos temporizados) e `skip`. No máximo 8 teclas pressionadas ao mesmo tempo. `params` e `meta` só podem conter valores JSON com chaves string.
- **Ambiente de avaliação**: sem internet. É permitido usar um servidor de modelo local (ex.: vLLM em `localhost`). Jogos ocultos são usados na avaliação; `obs.info` só traz `game_id`/`title`/`genre` nos jogos públicos de exemplo, então **não dependa desses campos**: use `description` e `controls`, que sempre vêm.
- **Pontuação**: por jogo, `(valor - floor) / (reference - floor)`, limitado (ver `gga/scoring.py`); o placar é a **média simples** entre os jogos.
- **Jogos públicos** (`games.json`, episódios padrão de 10 min):

| id | gênero | métrica | referência |
|---|---|---|---|
| `asteroid_capitalist` | Action | dólares | 5760 |
| `blarglike` | Adventure | andar × nutrientes (floor 1) | 902 |
| `cavebots` | Strategy | segundos de sobrevivência | 600 |
| `off_line` | Racing | tempo sobre a linha | 781 |

- Execuções locais usam as builds originais dos jogos, sem as correções e sementes fixas da avaliação, e **não são pontuadas** (o dataset não traz os leitores de score). Os números locais servem para comparar versões do agente, não para prever o placar.

## Stack

- **Python** com **pandas**, **numpy**, **scikit-learn** e **matplotlib** para análise de execuções e eventuais modelos.
- **Notebooks Jupyter** editados e executados no **VS Code**.
- O runner local (`gga.runner`) usa também `fastapi`, `uvicorn`, `playwright==1.60.0` (mesma versão do kit, com Chromium v1223) e `pillow`. Estão instalados no `.venv` e listados em `requirements.txt`. Não adicione outras bibliotecas sem antes perguntar e justificar a necessidade.
- **O harness `gga` só roda em Linux** (usa `xvfb-run`, `os.killpg`, `os.setsid`, `signal.SIGHUP`, `pass_fds`). No Windows nativo, `python -m gga.runner` falha logo na largada com `AttributeError: module 'signal' has no attribute 'SIGHUP'`. Para rodar os jogos localmente é preciso usar Linux (ex.: WSL2). Não edite o harness para contornar isso.
- Os arquivos em `kit/` (wheels `manylinux`/cp313, `.deb`, Chromium Linux) são para o contêiner Linux do Kaggle e **não funcionam no Windows**. Localmente, instale pelo pip/playwright normal, depois de aprovado.
- O próprio `agent.py` deve depender o mínimo possível de bibliotecas: só o que existe no ambiente de avaliação.

## Estrutura do projeto

```
data/
  raw/
    generalist-gaming-agent/   # kit oficial da competição, SOMENTE LEITURA
      gga/                     # harness: protocol, runner, game, scoring...
      kaggle_evaluation/       # servidor de inferência / gateway do Kaggle
      submission/agent.py      # template oficial do agente
      assets/                  # builds web dos 4 jogos públicos
      games.json               # descrição, controles e regras de pontuação
      kit/                     # dependências Linux para o Kaggle
  interim/      # execuções locais (runs/), frames salvos, logs
  processed/    # tabelas consolidadas de resultados por versão do agente
notebooks/      # análises das execuções e relatórios (.ipynb)
src/            # código do agente e utilitários (o agente da submissão fica aqui)
reports/
  figures/      # gráficos exportados
```

- `data/raw/generalist-gaming-agent/` é uma cópia intacta do dataset: **nunca edite**. Para alterar o agente, trabalhe em `src/` (ex.: `src/agent.py`, partindo do template).
- Saídas de `gga.runner` vão para `data/interim/runs/` usando `--out`.
- Nomeie notebooks com prefixo numérico e descrição: `01-exploracao-jogos.ipynb`, `02-baseline-agente.ipynb`.
- Lógica usada em mais de um lugar vai para `src/` como função e é importada, não copiada.
- Use caminhos relativos à raiz do projeto (`pathlib.Path`), nunca caminhos absolutos.

## Executar localmente (WSL2)

O runner roda no Ubuntu do WSL2 (distro `Ubuntu`), não no Python do Windows. O `.venv` do Windows serve para notebooks e análise; o runner usa um venv Linux próprio.

**Setup (uma vez, num terminal do Ubuntu, pede a senha do sudo):**

```bash
cd /mnt/c/projetos/ciencia-dados
bash src/wsl/setup_wsl.sh            # apt + venv + Chromium; use --sem-apt se os pacotes já estiverem instalados
```

O `src/wsl/setup_wsl.sh` faz três coisas:
- instala Xvfb, `python3-venv` e as libs/fontes do Chromium;
- cria o venv em `~/.venvs/gga` (fastapi, uvicorn, pillow, `playwright==1.60.0`, numpy);
- copia o Chromium v1223 de `kit/browsers` para `~/.cache/gga-browsers`, sem alterar o kit.

**Rodar jogos (do PowerShell, na raiz do projeto):**

```powershell
wsl -d Ubuntu -- bash src/wsl/rodar_runner.sh --game off_line --agent src/agent.py --minutes 1 --out data/interim/runs/<nome>
wsl -d Ubuntu -- bash src/wsl/rodar_runner.sh --games all --agent src/agent.py --out data/interim/runs/<nome>
```

O `src/wsl/rodar_runner.sh` define `PYTHONPATH` e `PLAYWRIGHT_BROWSERS_PATH` e repassa os argumentos para `python -m gga.runner`.

- **Sempre use o wrapper, nunca o runner direto com caminhos relativos.** O gateway do harness roda com cwd dentro do kit, então um `--out` relativo gravaria o vídeo em `data/raw/`. O wrapper converte `--out` e `--agent` em caminhos absolutos.
- `--agent random` **não funciona**: os baselines embutidos ficam em `agents/`, que não vem no dataset. A referência disponível é o template oficial: `--agent data/raw/generalist-gaming-agent/submission/agent.py`.
- `--frames` salva o que o agente viu em cada passo.
- Cada execução grava `run.json`, `agent.log` (os `print` do agente) e, por jogo, `episode.json`, `steps.jsonl`, `final.jpg`, `gateway.log` e `video/*.webm`.
- `score` sai `null` localmente: o dataset não traz os leitores de score.
- O Ubuntu 26.04 usa Python 3.14, e o Kaggle usa 3.13 (wheels `cp313` do kit): não use recursos exclusivos do 3.14 no `agent.py`.
- **Velocidade nesta máquina (2026-12-01):** o harness padrão (Xvfb, renderização por CPU com llvmpipe) roda o `asteroid_capitalist` a ~0,5x. Jogo abaixo de 1,0x é cortado pelo limite de relógio, e um episódio de 10 min vira ~316 s de jogo. Com GPU (`GGA_HEADLESS=1 GALLIUM_DRIVER=d3d12 LD_LIBRARY_PATH=/usr/lib/wsl/lib`, usado pelo `src/wsl/baseline.sh`) as velocidades sobem para: off_line 0,98x, cavebots 0,70x, asteroid 0,69x, blarglike 0,41x. Confira sempre `render_stats.speed` e `game_s` em `episode.json`.
- `--frames` gravando em `/mnt/c` atrasa as respostas do agente: grave no disco do WSL (`~/gga-runs`) e copie depois, como faz o `baseline.sh` via `pos_episodio.sh`.
- `src/wsl/parar_baseline.sh` interrompe um baseline em andamento. `src/wsl/rodar_visivel.sh` roda uma partida com o navegador visível (WSLg).
- Testado em 2026-12-01: `off_line`, 1 min, template oficial. Resultado: 299 passos, 0 descartados ou atrasados, velocidade 0.999, WebGL via Mesa llvmpipe, modo headed (Xvfb), carga de ~20 s.

## Validação antes de submeter (obrigatória)

Implemente as checagens como funções em `src/` (por exemplo `src/validacao.py`) que usam `assert` ou levantam exceções com mensagens claras. No mínimo:

1. **Contrato**: `Agent` importa sem erro, `Agent()` constrói, `step` devolve uma `Action` válida para observações sintéticas.
2. **Ações válidas**: nomes de ferramenta, teclas (`gga.protocol.NAMED_KEYS`), coordenadas dentro do viewport (`obs.info["width"]`/`["height"]`), no máximo 8 teclas, `params`/`meta` serializáveis em JSON com chaves string.
3. **Latência**: tempo de `step` medido (média, p95, máximo); deve caber folgadamente nos 200 ms do ciclo, e nunca perto dos 90 s.
4. **Robustez**: nenhuma exceção em `step` nas execuções locais (verificar `agent.log` e `obs.last_action["notice"]`).
5. **Troca de jogo e reinício**: o estado por jogo é reiniciado quando `elapsed_s` volta a 0 e após `reload`/`relaunch`.
6. **Generalização**: o agente não pode depender de `game_id`, `title` ou `genre`, nem de lógica feita sob medida para um jogo público que não sirva para jogos ocultos.

## Experimentos e avaliação

- Sempre compare com referências simples: o agente `random` e o template oficial (`submission/agent.py`).
- Avalie por jogo e pela média normalizada (mesma regra de `gga/scoring.py`, aplicada aos valores brutos que você conseguir medir).
- Os jogos têm aleatoriedade: repita cada configuração em vários episódios e reporte média ± desvio, não um único resultado.
- Fixe sementes nos componentes do agente (`random_state=42` / `np.random.default_rng(42)`).
- Registre cada versão do agente avaliada (identificador, data, parâmetros) junto com os resultados em `data/processed/`.

## Documentação das análises

- Cada notebook começa com uma célula Markdown contendo: **objetivo**, **fonte dos dados**, **data** e **principais conclusões** (atualizadas ao final).
- Antes de cada bloco de código relevante, uma célula Markdown explica o que será feito e por quê; depois dele, o que foi observado.
- Registre premissas, decisões e limitações (ex.: diferenças entre a execução local e a avaliação).
- Gráficos (matplotlib) sempre com título, rótulos nos eixos com unidades e legenda quando houver mais de uma série.
- Funções em `src/` têm docstrings e type hints.

## Estilo de código

- Siga PEP 8; nomes descritivos para variáveis e funções.
- Prefira operações vetorizadas do numpy/pandas a laços `for` sobre pixels ou linhas; isso também importa para a latência do agente.
- Mantenha notebooks executáveis de cima a baixo ("Restart & Run All" deve funcionar).
- Evite células com saídas enormes; não imprima frames ou observações inteiras.
