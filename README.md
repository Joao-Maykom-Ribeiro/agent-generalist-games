# Agente generalista para jogos de navegador (Kaggle GGA)

Este projeto é a minha participação na competição do Kaggle **Generalist Gaming Agent (GGA)**.
O desafio é escrever **um único agente** que joga vários jogos de navegador que ele nunca viu.
A cada 200 ms o agente recebe uma imagem da tela e devolve uma ação de teclado ou mouse.

O agente daqui é **heurístico e não usa modelo**. Ele lê a descrição e os controles do jogo,
escolhe uma estratégia e decide cada jogada em poucos milissegundos, só com `numpy` e `Pillow`.
Junto com ele há um conjunto de ferramentas para medir versões do agente com rigor:
execução local dos jogos, leitura do placar por OCR, validação antes de submeter e
comparação contra baselines.

---

## Sumário

1. [A competição em poucas palavras](#a-competição-em-poucas-palavras)
2. [Como o agente funciona](#como-o-agente-funciona)
3. [Resultados](#resultados)
4. [Estrutura do repositório](#estrutura-do-repositório)
5. [Como rodar](#como-rodar)
6. [Metodologia de avaliação](#metodologia-de-avaliação)
7. [Limitações e próximos passos](#limitações-e-próximos-passos)

---

## A competição em poucas palavras

- **Contrato:** a submissão é um arquivo `agent.py` com uma classe `Agent` e o método
  `step(obs, tools) -> Action`. O mesmo objeto joga todos os jogos, um depois do outro.
- **Tempo real:** o jogo roda a 20 quadros por segundo e **não espera** o agente. Há um ponto
  de decisão a cada 4 quadros (200 ms). Decidir rápido significa agir mais vezes.
- **Ações:** clicar, mover o mouse, arrastar, rolar, apertar ou segurar teclas e sequências
  temporizadas de até 200 passos.
- **Jogos ocultos:** a nota oficial vem de jogos que não são publicados. Por isso o agente
  **não pode depender** do nome ou do gênero do jogo; ele só pode usar o texto de
  `description` e `controls`, que sempre vem.
- **Pontuação:** por jogo, `(valor − piso) / (referência − piso)`, limitada; o placar é a média
  simples entre os jogos.
- **Sem internet** durante a avaliação.

Os quatro jogos públicos usados para desenvolver e testar:

| jogo | gênero | o que mede | referência |
|---|---|---|---|
| `asteroid_capitalist` | ação | dólares | 5760 |
| `blarglike` | aventura (roguelike por turnos) | andar × nutrientes | 902 |
| `cavebots` | estratégia | segundos sobrevividos | 600 |
| `off_line` | corrida | tempo sobre a linha | 781 |

---

## Como o agente funciona

O código está em [`src/agent.py`](src/agent.py). A ideia geral:

```
description + controls  ──►  perfil do jogo  ──►  escolha da política
                                                     │
quadro (JPEG) ──► percepção (cores, movimento, botões) ──► política ──► ação
                                                     │
                         camadas genéricas: menus e recuperação de travamento
```

### 1. Perfil do jogo (a partir do texto)

O agente procura no texto:
- as teclas de movimento (setas ou WASD);
- as teclas para começar, recomeçar e agir;
- se o jogo usa o mouse para mirar, atirar ou clicar no mapa;
- se o jogo é por turnos;
- **objetivos de cor**, como *"stay on the green line"*, *"collect blue"* ou *"avoid orange"*.

### 2. Quatro políticas

| política | quando entra | o que faz |
|---|---|---|
| **cores** | há teclas de movimento e objetivos de cor | Separa a tela em objetos por cor. Descobre qual deles é o avatar vendo qual obedece às teclas (um toque rápido para a esquerda e para a direita). Estima a velocidade dos objetos e planeja, a cada decisão, a tecla e por quantos quadros segurá-la para ficar sobre a cor certa e longe das perigosas. |
| **turnos** | o jogo é por turnos | Em jogos de grade, acha o avatar e o tamanho da célula pela resposta às teclas. Aprende paredes e chão pelas batidas e vai até os itens pelo caminho mais curto (Dijkstra). Se não achar o avatar, passeia mantendo a direção. |
| **tempo_real** | ação contínua | Segura combinações de teclas de movimento. Se o mouse mira, aponta para o que se mexe e segura o tiro. |
| **mouse** | jogos guiados pelo mouse | Cliques e movimentos do ponteiro, com a tecla de construção, dentro da área de jogo. |

### 3. Camadas genéricas

- **Menus:** um detector de botões (retângulos com borda, centralizados) clica para começar a
  partida. Se o clique não muda a tela, tenta outro botão.
- **Travamento:** se a tela fica parada (ou só repete os mesmos quadros) apesar das ações, o
  agente tenta, em rodízio, as teclas de recomeçar, o botão encontrado e o centro da tela.
- **Troca de jogo:** quando `elapsed_s` volta a zero, ou depois de um `reload`/`relaunch`, todo
  o estado do jogo anterior é descartado.

### 4. Desempenho

Cada decisão decodifica o JPEG já em escala reduzida e usa operações vetorizadas do `numpy`.
A latência média fica entre 2 e 15 ms por decisão, contra 200 ms disponíveis.

---

## Resultados

Média normalizada nos 4 jogos públicos: 3 episódios de 10 minutos por versão, com o mesmo
protocolo para todos os agentes (ver [Metodologia](#metodologia-de-avaliação)).

| agente | média ± desvio | asteroid | blarglike | cavebots | off_line |
|---|---|---|---|---|---|
| template oficial (segura →) | 0,001 | 0,00 | 0,000 | 0,00 | 0,00 |
| aleatório | 0,131 ± 0,011 | 0,05 | 0,002 | 0,41 | 0,06 |
| v0.2: política de cores | 0,211 ± 0,011 | 0,31 | 0,000 | 0,40 | 0,13 |
| **v0.3: detecção de tela repetida** | **0,275 ± 0,065** | 0,26 | 0,001 | 0,65 | 0,19 |
| v0.4: política de grade | 0,239 ± 0,026 | 0,23 | 0,007 | 0,57 | 0,16 |
| v0.5: campo e borda na política de cores | 0,216 ± 0,029 | 0,22 | 0,005 | 0,52 | 0,13 |

Como ler essa tabela:
- Todas as versões ganham do aleatório e do template em **3 de 3 episódios**.
- Com só 3 episódios, as diferenças entre v0.3, v0.4 e v0.5 ficam **dentro do ruído**. Na v0.4,
  o código dos outros três jogos é idêntico ao da v0.3, então a queda nesses jogos é variação
  entre episódios.
- O **blarglike** continua perto de zero em todas as versões; é o maior ponto fraco.
- Estes números são **locais**. O kit público usa as builds originais dos jogos, sem as
  correções e as sementes fixas da avaliação, e o valor de cada jogo é lido da tela por OCR.
  Eles servem para comparar versões entre si, não para prever o placar do Kaggle.

---

## Estrutura do repositório

```
.
├── README.md
├── CLAUDE.md                       # regras e convenções do projeto (contexto detalhado)
├── requirements.txt                # dependências do ambiente de análise (Windows)
├── notebooks/
│   └── 90-submissao-kaggle-v0.3.ipynb   # notebook de submissão (agente v0.3 embutido)
├── reports/figures/                # gráficos exportados
└── src/
    ├── agent.py                    # o agente (versão em desenvolvimento)
    ├── agentes/aleatorio.py        # agente aleatório usado como baseline
    ├── validacao.py                # checagens obrigatórias antes de submeter
    ├── ambiente_teste.py           # jogo sintético para testar a política de cores sem navegador
    ├── ocr_placar.py               # lê o placar na tela dos quadros salvos (tesseract)
    ├── consolidar_avaliacao.py     # junta episódios e calcula médias normalizadas
    ├── gerar_notebook_submissao.py # gera o notebook do Kaggle a partir de um agent.py
    └── wsl/                        # scripts bash para rodar os jogos no Linux (WSL2)
        ├── setup_wsl.sh            # prepara o Ubuntu: pacotes, venv e Chromium
        ├── rodar_runner.sh         # wrapper do runner oficial (caminhos absolutos)
        ├── baseline.sh             # baseline: template × aleatório
        ├── avaliar_agente.sh       # avalia uma versão com o mesmo protocolo
        ├── pos_episodio.sh         # reduz vídeos e move a execução para data/
        ├── ocr_placar.sh           # roda o OCR no venv do WSL
        └── fila_v0*.sh, ...        # filas de avaliação de cada versão
```

**A pasta `data/` não está no repositório.** Ela guarda o kit da competição, as execuções
(quadros e vídeos, vários GB) e as tabelas de resultados. Para recriá-la:

```
data/
  raw/generalist-gaming-agent/   # kit oficial baixado do Kaggle (somente leitura)
  interim/runs/                  # execuções locais
  processed/                     # tabelas de resultados (OCR, comparações, versões)
```

---

## Como rodar

### Pré-requisitos

- Python 3.13 (o mesmo do Kaggle) para o ambiente de análise.
- **Linux para rodar os jogos.** O harness oficial usa `xvfb-run`, `os.setsid` e sinais POSIX,
  então não roda no Windows nativo. No Windows, use o **WSL2** com Ubuntu.
- O kit da competição, baixado da página do Kaggle e extraído em
  `data/raw/generalist-gaming-agent/`.

### 1. Ambiente de análise (Windows ou Linux)

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

### 2. Ambiente dos jogos (WSL2 / Ubuntu)

Num terminal do Ubuntu, na raiz do projeto. O script pede a senha do `sudo`.

```bash
bash src/wsl/setup_wsl.sh            # use --sem-apt se os pacotes já estiverem instalados
```

O script instala o Xvfb e as bibliotecas do Chromium, cria o venv `~/.venvs/gga` com
`playwright==1.60.0` e copia o Chromium do kit para `~/.cache/gga-browsers`. O OCR também
precisa do `tesseract-ocr`, que vem do `apt`.

### 3. Jogar

Do PowerShell, na raiz do projeto. Use sempre o wrapper, que converte os caminhos em absolutos.

```powershell
# um jogo, 1 minuto, salvando os quadros que o agente viu
wsl -d Ubuntu -- bash src/wsl/rodar_runner.sh --game off_line --agent src/agent.py --minutes 1 --frames --out data/interim/runs/teste

# os 4 jogos públicos
wsl -d Ubuntu -- bash src/wsl/rodar_runner.sh --games all --agent src/agent.py --out data/interim/runs/todos
```

Cada execução grava `run.json`, `agent.log` e, por jogo, `episode.json`, `steps.jsonl`,
`final.jpg` e o vídeo. O campo `score` sai `null` localmente, porque o kit não traz os leitores
de pontuação; é por isso que existe o OCR.

Para acelerar a renderização com a GPU do WSL, use `GGA_HEADLESS=1 GALLIUM_DRIVER=d3d12`.
Os scripts de avaliação já fazem isso. Confira sempre `render_stats.speed` em `episode.json`:
um jogo que roda abaixo de 1,0x é cortado pelo limite de tempo do relógio.

### 4. Validar o agente antes de submeter

```powershell
$env:PYTHONPATH = "data/raw/generalist-gaming-agent"
.venv\Scripts\python -m src.validacao src/agent.py
.venv\Scripts\python -m src.validacao src/agent.py --quadros data/interim/runs/teste
```

A validação confere:
- o contrato da classe;
- ações válidas: teclas, coordenadas dentro da tela e no máximo 8 teclas seguradas;
- `params` e `meta` serializáveis em JSON;
- a latência (média, p95 e máximo);
- o reinício do estado na troca de jogo;
- que o agente não usa `game_id`, `title` nem `genre`.

### 5. Avaliar uma versão e comparar

```powershell
# 3 episódios × 10 min nos 4 jogos (cerca de 45 min por episódio); retomável
wsl -d Ubuntu --cd <raiz-no-wsl> -- bash src/wsl/avaliar_agente.sh agente_vX caminho/do/agent.py 3 10

# lê o placar dos quadros salvos
wsl -d Ubuntu --cd <raiz-no-wsl> -- bash src/wsl/ocr_placar.sh data/interim/runs/avaliacao --saida data/processed/avaliacao_ocr

# junta tudo e compara com os baselines
.venv\Scripts\python -m src.consolidar_avaliacao data/processed/baseline_ocr data/processed/avaliacao_ocr
```

### 6. Testar sem navegador

O ambiente sintético imita a temporização do harness num jogo do tipo "fique na linha verde".
Serve para depurar a política de cores em segundos.

```powershell
.venv\Scripts\python -m src.ambiente_teste --agente src/agent.py --minutos 2 --episodios 3
```

### 7. Submeter no Kaggle

```powershell
.venv\Scripts\python -m src.gerar_notebook_submissao caminho/do/agent.py notebooks/90-submissao-kaggle-vX.ipynb --versao vX
```

O notebook gerado:
1. grava o `agent.py` em `/kaggle/working` e confere o sha256;
2. acha o dataset da competição;
3. sobe o `GGAInferenceServer` oficial.

No Kaggle, importe o notebook pela página da competição (Code → New Notebook → Import), deixe
a internet desligada, rode "Save & Run All" e envie essa versão.

---

## Metodologia de avaliação

- **Mesmo protocolo para todos os agentes:** 4 jogos, 3 episódios de 10 minutos, renderização
  na GPU e `--salt baseline-ep<k>` no episódio *k*. Assim o episódio *k* de cada agente é
  comparável ao mesmo episódio dos baselines (comparação pareada).
- **Baselines:** o template oficial (segura a seta para a direita) e um agente aleatório
  genérico ([`src/agentes/aleatorio.py`](src/agentes/aleatorio.py)), porque o agente aleatório
  embutido no harness não vem no kit.
- **Medição:** o OCR lê o placar desenhado na tela em cada quadro salvo. Os valores extremos
  foram conferidos à mão nas telas de fim de vida.
- **Normalização:** a mesma regra de `gga/scoring.py`. O relatório traz a média ± desvio entre
  episódios, não um resultado isolado.
- **Rastreabilidade:** cada versão avaliada é uma cópia congelada do `agent.py`, registrada com
  sha256, data, protocolo e resultado numa tabela de versões.
- **Sementes fixas** nos componentes aleatórios do agente (`42`).

---

## Limitações e próximos passos

- **Blarglike:** ainda perto de zero. A política de grade acha o avatar e alguns itens, mas
  pontua pouco.
- **Poucos episódios:** com 3 episódios, o desvio (0,03 a 0,065) é do mesmo tamanho que as
  diferenças entre versões. Comparar versões parecidas exige de 6 a 8 episódios.
- **Generalização:** as políticas foram ajustadas em só 4 jogos. O desempenho nos jogos ocultos
  é a grande incógnita, e a nota oficial do Kaggle vai responder isso.
- **Velocidade local:** nesta máquina alguns jogos rodam abaixo do tempo real (0,4x a 0,7x),
  então os episódios locais têm menos tempo de jogo que os da avaliação.
- **Sem modelo:** a competição permite um servidor de modelo local (por exemplo, vLLM). Ele
  pode valer a pena quando as heurísticas pararem de melhorar.
