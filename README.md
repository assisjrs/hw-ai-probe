# Hardware AI Probe

**Descubra em segundos o que sua máquina realmente entrega para IA — para você e para o seu agente de IA.**

[![PyPI](https://img.shields.io/pypi/v/hw-ai-probe.svg)](https://pypi.org/project/hw-ai-probe/)
[![Testes](https://github.com/assisjrs/hw-ai-probe/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/assisjrs/hw-ai-probe/actions/workflows/tests.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Licença MIT](https://img.shields.io/badge/licen%C3%A7a-MIT-green.svg)](https://github.com/assisjrs/hw-ai-probe/blob/main/LICENSE)
[![Dependências: nenhuma](https://img.shields.io/badge/depend%C3%AAncias-nenhuma%20no%20n%C3%BAcleo-brightgreen.svg)](https://github.com/assisjrs/hw-ai-probe/blob/main/pyproject.toml)
[![Suporte: Windows & Linux](https://img.shields.io/badge/suporte-Windows%20%7C%20Linux%20x64-informational.svg)](https://github.com/assisjrs/hw-ai-probe/blob/main/docs/adr/0019-windows-e-linux-iguais.md)

Inventário unificado de **CPU, GPUs, NPUs, memória e discos**, uso ao vivo, expectativa real de **tokens/s para LLMs (de 0,5B a 671B, os três maiores que cabem em cada chip)**, benchmarks sintéticos **auto-conferidos** e vigilância de execuções longas — em tabela limpa no terminal, API Python ou JSON contratual.

- **Pronto para trabalhar com agentes de IA:** CLI autodescritiva (`api-resources -o json`, `explain`), saída sanitizada (sem nome de usuário, máquina ou pasta pessoal) e sem precisar subir servidor MCP nem daemon.
- **Economize Tokens:** Com essa ferramenta seu agente tem todas as informações necessárias e não precisa gastar tokens cruzando os dados e/ou buscando as informações via chamadas externas.
- **Zero dependências no núcleo e 100% offline:** só biblioteca padrão Python (≥ 3.10); sonda CUDA, OpenVINO, DirectML e Vulkan (`wgpu`) nos ambientes Python que você já tem, sem instalar nem baixar nada.
- **Números que se provam:** toda medida passa por conferência automática (`sha256` ou referência na CPU); avisa se o notebook está na bateria, se a GPU caiu em PCIe lento ou se o sandbox bloqueou leituras do sistema.

![Inventário e uso ao vivo com hw-ai-probe](https://raw.githubusercontent.com/assisjrs/hw-ai-probe/main/docs/img/overview.png)

**Navegação rápida:** [O que resolve na prática](#o-que-resolve-na-prática) · [Comece em 60 segundos](#comece-em-60-segundos) · [Usando com seu agente de IA](#usando-com-seu-agente-de-ia) · [Score de IA e tokens/s](#score-de-ia-teto-de-tokenss-e-calibração) · [Sentinela e API Python](#sentinela-de-execuções-e-biblioteca-python) · [Segurança e suporte](#segurança-privacidade-e-suporte-oficial) · [Desenvolvimento](#desenvolvimento-e-licença) · [Referência técnica (Parte 2)](#parte-2--para-agentes-de-ia)

---

## O que resolve na prática

| Sua dúvida no dia a dia | Comando | O que você descobre |
|---|---|---|
| O que esta máquina tem e qual runtime está pronto? | `hw get devices` | Lista CPU, GPUs e NPU (`cpu.0`, `gpu.0`, `npu.0`), drivers, VRAM e backends ativos (`cuda`, `openvino`, `vulkan`…) — ou `hint` do que instalar |
| Qual LLM cabe aqui e a quantos tokens/s roda? | `hw run benchmark ai` | Calcula `llm_<N>b_int4_tok_s` pela banda real medida para os três maiores tamanhos (de 0,5B a 671B) que cabem na memória de cada chip, com 1 GB de folga para contexto/runtime |
| Meu notebook entrega o que promete no papel? | `hw get capability` vs `hw run benchmark ai` | Compara TOPS declarados e banda teórica contra o que realmente rodou e conferiu em cada chip e em cada runtime |
| O hardware está livre, aquecendo ou gargalado no PCIe? | `hw get usage` | Uso atual de RAM, CPU, GPU e NPU, VRAM dedicada/compartilhada, temperatura, clock e geração/linhas PCIe agora |
| O SSD e a RAM entregam velocidade real sem cache mentiroso? | `hw run benchmark disk --folder <pasta>` / `memory` | Leitura direta sem cache do SO (`unbuffered`), escrita com `fsync` e cópia em memória, sempre validados por `sha256` |
| Um treino ou lote longo travou, caiu por VRAM ou morreu? | `hw get health --log runs.jsonl` | Distingue `running`, `stalled` (sem batimento), `lost` (processo sumiu) e erros classificados (`out_of_memory`, `device_lost`, `timeout`) |

**Por que usar em vez de checar ferramentas soltas?**
- **`nvidia-smi`** enxerga só NVIDIA; o `hw-ai-probe` coloca na mesma régua **GPU dedicada, GPU integrada, NPU, CPU, RAM e discos** (inclusive em Windows em português, onde `Get-Counter` costuma falhar).
- **Comandos do sistema** (`lscpu`, `Get-CimInstance`, `dxdiag`) mudam por SO e não dizem quais runtimes de IA funcionam nem medem TOPS/tokens por segundo.
- **Benchmarks visuais** são ótimos para comparar placas na mão, mas não entregam um contrato JSON estável para scripts e agentes automatizarem decisões.

---

## Comece em 60 segundos

### 1. Instalar

Requer **Python 3.10 ou mais novo**. O jeito recomendado é o [uv](https://docs.astral.sh/uv/getting-started/installation/) (ou o [pipx](https://pipx.pypa.io/)): ele instala a ferramenta num ambiente só dela e põe os dois comandos no `PATH` — `hw-ai-probe` (o nome completo, para scripts e agentes) e `hw` (o atalho do dia a dia). Se `hw` já for outro programa na sua máquina, use `hw-ai-probe`.

**Windows (PowerShell):**
```powershell
uv tool install hw-ai-probe
uv tool update-shell          # só na primeira vez: põe a pasta das ferramentas no PATH (abra um terminal novo depois)
hw-ai-probe version
```

**Linux:**
```bash
uv tool install hw-ai-probe
uv tool update-shell          # só na primeira vez: põe ~/.local/bin no PATH (abra um terminal novo depois)
hw-ai-probe version
```

| Outra forma | Comando |
|---|---|
| Sem o uv | `pipx install hw-ai-probe` e, na primeira vez, `pipx ensurepath` |
| Dentro de um ambiente Python seu (venv) | `python -m pip install hw-ai-probe` (no Linux, fora de um venv o pip recusa: PEP 668) |
| A versão em desenvolvimento, do GitHub (precisa do `git`) | `uv tool install "git+https://github.com/assisjrs/hw-ai-probe.git"` |
| De um clone, editável | `python -m pip install -e <pasta do clone>` |
| Fixar a série atual (a 0.x pode mudar entre versões menores) | `uv tool install "hw-ai-probe>=0.3,<0.4"` |
| Atualizar / remover | `uv tool upgrade hw-ai-probe` / `uv tool uninstall hw-ai-probe` |

**Status:** alfa (0.x) — a linha de comando e o contrato JSON ainda podem mudar até a 1.0; toda mudança sai no [CHANGELOG.md](https://github.com/assisjrs/hw-ai-probe/blob/main/CHANGELOG.md).

**Preciso instalar PyTorch, OpenVINO ou DirectML antes?** Não:

| O que você tem instalado | O que já funciona de imediato |
|---|---|
| **Só Python ≥ 3.10** *(zero dependências extras)* | Inventário completo, uso ao vivo, capacidade declarada, benchmarks de memória e disco (`sha256`), sentinela de execuções |
| **PyTorch (CUDA), OpenVINO ou ONNX Runtime com DirectML** *(no mesmo Python ou noutro venv)* | Tudo acima **+** benchmark real de IA (`run benchmark ai`), TOPS medidos, teto de tokens/s e score |
| **`wgpu` e NumPy** *(Vulkan, em qualquer GPU com driver Vulkan)* | Tudo acima **+** a banda de memória medida da GPU e o teto de tokens/s (sem TOPS nem score) |

Se os runtimes de IA moram em outros ambientes Python, aponte a pasta uma única vez — o `hw-ai-probe` descobre e executa em subprocesso isolado (`-I`), sem sujar seu ambiente:

```bash
hw set python-search <pasta dos ambientes>        # ou: hw set backend-python openvino <caminho/python>
hw get config
```

### 2. Usar em três degraus (do mais leve ao mais pesado)

```bash
# Degrau 1 — ~2 s, só leitura: o que existe e o que está pronto
hw get devices                                    # tabela limpa (-o wide: tudo; -o json: máquinas)
hw describe device gpu.0                          # todos os detalhes de um dispositivo
hw scan devices --file inventario.json            # grava o inventário completo onde você mandar

# Degrau 2 — instantâneo, sem aquecer os chips
hw get capability                                 # TOPS e banda declarados (o que cada chip promete)
hw get usage                                      # uso atual de RAM, CPU, GPUs e NPU, temp, clock e PCIe

# Degrau 3 — carga real (~1 min na tomada para IA; segundos para RAM/disco)
hw run benchmark ai                               # TOPS medidos, banda, LLM tok/s e score (evite com GPU em uso)
hw run benchmark memory                           # GB/s de cópia em RAM, conferido por sha256
hw run benchmark disk --folder <pasta>            # MB/s de escrita/leitura sem cache do SO, conferido (cria a pasta se faltar)
```

![Capacidade declarada, TOPS medidos e score de IA](https://raw.githubusercontent.com/assisjrs/hw-ai-probe/main/docs/img/benchmark-ai.png)

### No Claude Code: o plugin

O repositório também é um marketplace de plugins do Claude Code. Dentro do Claude Code (no terminal ou na aba Code do app), rode:

```
/plugin marketplace add assisjrs/hw-ai-probe
/plugin install hw-ai-probe@hw-ai-probe
```

No app do Claude, o mesmo pelo menu: **Configurações → Plugins → Adicionar → Adicionar marketplace**, com `assisjrs/hw-ai-probe`, e depois instale o plugin `hw-ai-probe`.

O plugin traz a skill que ensina o Claude a usar o `hw-ai-probe` (o comando precisa estar instalado, como acima); ela fica disponível como `/hw-ai-probe:hw-ai-probe` e o Claude a usa sozinho quando a conversa pede. Para atualizar: `/plugin marketplace update hw-ai-probe`. Sem o Claude Code, as outras formas de instalar a skill estão em [Usando com seu agente de IA](#usando-com-seu-agente-de-ia).

### Autocompletar no terminal (Tab, opcional)

Altera o perfil do seu shell; faça só se quiser. O Tab completa o verbo, o recurso, os nomes fixos (`run benchmark ai|disk|memory`),
os recursos do `explain`, as opções depois de um `-` e os formatos depois de `-o`. No Windows PowerShell 5.1, as opções depois de um
`-` não completam: ele não chama o completador para uma palavra que começa com `-` (o resto completa; no PowerShell 7, tudo).

```powershell
# PowerShell (adicione ao $PROFILE para manter sempre ativo)
hw-ai-probe completion powershell | Out-String | Invoke-Expression
```

```bash
# Bash (adicione ao ~/.bashrc)
source <(hw-ai-probe completion bash)
```

---

## Usando com seu agente de IA

Se você trabalha com **Claude Code, Gemini CLI, Codex, Cursor, GitHub Copilot** ou um agente próprio, o `hw-ai-probe` funciona como "olhos de hardware" confiáveis para o agente:

- **Fim dos chutes:** em uma chamada JSON, o agente sabe exatamente quais chips existem, quanto há de VRAM livre agora, quais runtimes funcionam e até o teto de tokens/s antes de sugerir ou baixar um modelo.
- **Menos tokens e menos loops de erro:** as respostas `-o json` são compactas e seguem o mesmo contrato de nomes em todos os comandos; qualquer erro esperado retorna código `2` com `{"error": "...", "hint": "..."}` dizendo como corrigir.
- **Seguro para dar a um agente autônomo:** nada é gravado em disco sem `--file`, `--folder` ou `--log`; a saída nunca vaza usuário, hostname nem pasta pessoal (`~`); se um sandbox bloquear WMI/PDH, o campo `warnings` avisa para o agente não achar que a GPU sumiu.
- **Acompanha tarefas longas sem ficar cego:** com `get health --log runs.jsonl -o json`, o agente verifica se um processo em segundo plano ainda está saudável, travou sem batimento ou falhou por falta de VRAM.

![Saída estruturada em JSON (-o json) para agentes e scripts](https://raw.githubusercontent.com/assisjrs/hw-ai-probe/main/docs/img/agent-json.png)

### Como conectar (zero servidor MCP, zero daemon)

1. **Zero configuração (só no `PATH`):** com o pacote instalado, basta pedir ao agente — ele descobre todos os verbos, recursos e campos sozinho via `hw-ai-probe api-resources -o json` e `hw-ai-probe explain <recurso> -o json`.
2. **Com a skill inclusa:** o [SKILL.md](https://github.com/assisjrs/hw-ai-probe/blob/main/plugins/hw-ai-probe/skills/hw-ai-probe/SKILL.md) faz o agente seguir desde o início as regras de leitura (`null` vs `0`, `checked: false`, `battery`, `warnings`). Jeitos de instalar:
   - **No Claude Code, como plugin:** `/plugin marketplace add assisjrs/hw-ai-probe` e depois `/plugin install hw-ai-probe@hw-ai-probe` (a skill fica disponível como `/hw-ai-probe:hw-ai-probe`);
   - **Pelo GitHub, em outras ferramentas:** `npx skills add assisjrs/hw-ai-probe` ou `gh skill install assisjrs/hw-ai-probe hw-ai-probe` (a skill segue o padrão Agent Skills; só a pasta dela é copiada);
   - **Offline, pelo pacote instalado:** `hw-ai-probe get skill --file <pasta de skills da sua ferramenta>/hw-ai-probe/SKILL.md` (por exemplo `~/.claude/skills/hw-ai-probe/SKILL.md` no Claude Code); nada é gravado fora do caminho que você der;
   - **Sem instalar nada:** peça ao agente para rodar `hw-ai-probe get skill` e seguir o texto.

**Exemplos do que pedir ao seu agente:**
> *"Rode `hw-ai-probe get devices -o json` e `hw-ai-probe get usage -o json` para ver o que esta máquina tem disponível agora e qual runtime está pronto."*
>
> *"Meça a capacidade real com `hw-ai-probe run benchmark ai -o json` e me diga qual tamanho de LLM em int4 cabe com folga e quantos tokens/s esperar."*

---

## Score de IA, teto de tokens/s e calibração

O benchmark de IA traduz métricas de hardware para decisões práticas, mantendo uma régua fixa para comparar máquinas antigas, atuais e futuras:

- **Tokens por segundo (`llm_<N>b_int4_tok_s`):** para gerar cada token, um LLM lê todos os pesos da memória uma vez — logo o teto teórico é `melhor banda conferida ÷ tamanho dos pesos em int4` (o maior valor entre `memory_bandwidth_gb_s` e o teste `int4 LLM decode` conferido daquele runtime, quando houver), reservando **1 GB de folga** para contexto KV, ativações e runtime. Os tamanhos vão de 0,5B a 671B (0,5, 1, 1,5, 3, 7, 14, 32, 70, 120, 235, 405 e 671), e cada chip mostra uma **faixa de três**: os três maiores que cabem na sua memória (uma placa de 2 GB mostra 0,5B, 1B e 1,5B; uma de 24 GB, 7B, 14B e 32B). Quando cabem menos de três, a faixa é a dos três menores e os que não cabem saem `null`; sem banda conferida (o chip não foi medido), a faixa sai toda `null`. A tabela ganha uma coluna para cada tamanho que algum chip tem. Na prática, inferência real em `llama.cpp`, Ollama ou OpenVINO GenAI costuma atingir **60–85%** desse teto.
- **Score do chip:** combina **computação** (média geométrica de `int8` e `fp16` medidos no chip), **banda de memória** (matriz × vetor) e **memória útil para IA** (linear até 8 GB e `+1` ponto a cada dobra acima disso — 16 GB = 2, 32 GB = 3… — para valorizar modelos maiores sem deixar 128 GB de RAM lenta vencer uma GPU rápida). O chip de referência (**10 TOPS, 100 GB/s, 8 GB**) vale **1000**, sem teto.
- **Score da máquina:** informa `best_score` (o que uma única tarefa alcança no melhor chip) e `total_score` (capacidade paralela somada por **domínio de memória**: cada GPU dedicada conta à parte; entre CPU, GPU integrada e NPU, que dividem a RAM, entra o melhor).
- **Conferência e fonte de energia:** resultados que falham na verificação contra a CPU saem com `checked: false` e não pontuam; notebooks na bateria (`power_source: battery`) exibem aviso porque costumam medir 30–60% menos. O resultado também diz o perfil de energia (`power_profile`: o plano do Windows ou o perfil do Linux) e, por chip, a maior temperatura durante a medida (`peak_temperature_c` do chip e `peak_cpu_temperature_c` da CPU): um chip perto do limite reduz o clock e mede menos.

### Calibração contra o Geekbench AI (2026-12-12)

Os pontos absolutos não são idênticos aos do Geekbench AI (que executa modelos completos), mas a **proporção entre os chips** bate de perto. Comparação das medianas públicas do [Geekbench Browser](https://browser.geekbench.com/search?k=ai&q=Core+Ultra+7+155H) para o Core Ultra 7 155H via OpenVINO (CPU: 30 resultados; Arc integrada: 35; NPU: 82) contra o `hw-ai-probe` (base NPU = `1,00`):

| Chip | Geekbench AI quantizado | `hw-ai-probe` int8 | Geekbench AI meia precisão | `hw-ai-probe` fp16 |
|---|---:|---:|---:|---:|
| NPU | 13.394 → `1,00` | 4,75 TOPS → `1,00` | 8.670 → `1,00` | 2,83 TOPS → `1,00` |
| Arc integrada | 18.713 → `1,40` | 6,86 TOPS → `1,44` | 12.396 → `1,43` | 3,21 TOPS → `1,13` |
| CPU | 6.421 → `0,48` | 2,51 TOPS → `0,53` | 2.668 → `0,31` | 0,75 TOPS → `0,27` |

A ferramenta também evidencia o peso do runtime no mesmo chip: uma RTX medida pelo caminho genérico do OpenVINO rende fração do que entrega via CUDA — exatamente como acontece no Geekbench ao comparar caminhos genéricos/DirectML contra CUDA nativo.

### Dúvidas rápidas sobre os números

- **Por que o valor medido é menor que o declarado?** O declarado é pico teórico em catálogo/driver; o medido reflete carga densa real, limite térmico/elétrico da máquina e o caminho do runtime ativo.
- **Por que uma GPU de 8 GB não traz `llm_14b_int4_tok_s`?** Pesos int4 de 14B (~7,7 GB) mais 1 GB de folga mínima ultrapassam 8 GB — o modelo não caberia inteiro na VRAM com espaço para contexto. A faixa dessa placa termina no maior que cabe: 1,5B, 3B e 7B. Cada chip traz só os campos da sua faixa; um tamanho ausente está fora dela.
- **Por que apareceu `warning:` antes da tabela?** Em ambientes restritos (como sandboxes), o WMI ou os contadores PDH podem ser bloqueados pelo sistema; o comando avisa em `stderr` para que você saiba que o retrato está parcial, sem corromper o JSON.
- **Posso comparar medidas feitas na bateria?** Evite: observe `power_source` na saída e ligue o notebook na tomada para comparações justas. Compare também `power_profile` (no Windows, "Equilibrado" × "Alto desempenho" muda o clock; o "modo de energia" do Windows 11, o controle deslizante sobre o plano, ainda não é lido) e as temperaturas de pico de cada chip (no Windows, a da CPU é a zona térmica ACPI mais quente, que pode não ser o próprio chip).

---

## Sentinela de execuções e biblioteca Python

Para pipelines, agendadores ou treinos demorados, a **Sentinela** grava eventos auditáveis em JSONL (`start`, `process`, `heartbeat`, `end`, `error`), confere se o PID original ainda está vivo (validando a hora de nascimento do processo para evitar falsos positivos quando o Windows reaproveita PIDs) e classifica erros comuns pela saída.

![Sentinela de execuções e benchmark de memória](https://raw.githubusercontent.com/assisjrs/hw-ai-probe/main/docs/img/sentinela-benchmark.png)

Tudo o que o console oferece também pode ser importado direto em Python (e `python -m hw_ai_probe` equivale ao comando `hw-ai-probe`):

```python
from hw_ai_probe import benchmarks, measurements, sentinel, usage
from hw_ai_probe.inventory import collect

inv = collect()                                      # dicionário completo (schema hw-ai-probe/inventory/v3)
now = usage.read()                                   # leitura atual de memória, CPU, GPUs e NPU
ram = benchmarks.memory(size_mb=64)                  # cópia em RAM validada por sha256
# disk = benchmarks.disk("/caminho/da/pasta")        # leitura sem cache (unbuffered) + sha256

# Vigiar um comando externo ou bloco Python no log auditável:
# sentinel.watch_process("runs.jsonl", "job-01", ["python", "train.py"], expected_s=60, timeout_s=600)
with sentinel.Run("runs.jsonl", "job-01", task="embed", device="gpu.0", expected_s=30,
                  sensors=lambda: usage.temperatures(inventory=inv)) as run:   # opcional: temperaturas no log e o pico no health
    run.heartbeat("batch 1/4")

runs = sentinel.health("runs.jsonl")                 # ok, error, running, stalled ou lost
history = measurements.load("measurements.json")     # lê/registra histórico por tarefa (measurements/v2)
```

---

## Segurança, privacidade e suporte oficial

- **Zero rede:** nenhum módulo importa bibliotecas de rede (garantido por guarda automática em `tests/guards/test_no_network.py`).
- **Telemetria dos runtimes desligada:** alguns runtimes de IA têm telemetria própria; o OpenVINO, por exemplo, tenta mandar um evento de uso a um servidor de análise assim que é importado. A lib desliga essa telemetria pelo mecanismo oficial de cada runtime: toda sonda e medida do OpenVINO roda com `OPENVINO_TELEMETRY_OPTOUT=1` (sem trocar o valor se você já definiu a variável), e o script de medida do DirectML chama `disable_telemetry_events()` do ONNX Runtime antes de cada sessão ([ADR-0023](https://github.com/assisjrs/hw-ai-probe/blob/main/docs/adr/0023-telemetria-dos-runtimes-desligada.md)). Fora da lib, nos seus próprios programas, o runtime segue a configuração dele.
- **Somente leitura por padrão:** comandos só gravam em disco quando você informa `--file`, `--folder`, `--log` ou altera a configuração em `~/.hw-ai-probe/config.json` (`HW_AI_PROBE_CONFIG`).
- **Saída pronta para colar:** nomes de usuário e computador são omitidos e a pasta pessoal vira `~` em toda saída, incluindo erros (`common.sanitize`, [ADR-0012](https://github.com/assisjrs/hw-ai-probe/blob/main/docs/adr/0012-saida-sem-dados-pessoais.md)).
- **Execução segura:** sondas externas rodam com `python -I` e timeout; no Windows x64, a leitura de instruções `cpuid` usa página W^X (gravável ou executável, nunca ambas ao mesmo tempo — [ADR-0009](https://github.com/assisjrs/hw-ai-probe/blob/main/docs/adr/0009-instrucoes-da-cpu.md)). Veja [SECURITY.md](https://github.com/assisjrs/hw-ai-probe/blob/main/SECURITY.md) para detalhes e relato de vulnerabilidades.

**Suporte oficial ([ADR-0019](https://github.com/assisjrs/hw-ai-probe/blob/main/docs/adr/0019-windows-e-linux-iguais.md)):** **Windows (x86-64)** e **Linux (x86-64)**, no mesmo nível (no Linux, CPU, GPU e NPU via `/proc` e `/sys`; nos dois, uso ao vivo de CPU, memória e GPUs com plugin). macOS, ARM e 32 bits não têm suporte oficial por enquanto (o macOS retorna inventário básico sem discos, áudio ou Neural Engine, sem garantias).

---

## Desenvolvimento e licença

```bash
python -m pytest tests -q                 # suíte completa (~20 s): guardas, unidade, integração
python -m pytest tests/guards -q          # só as guardas (< 1 s)
```

- **`tests/guards/`:** o pacote (versão, comandos, Python mínimo, avisos de terceiros de cada plugin, skill empacotada igual à do plugin, marketplace do Claude Code), zero rede, contrato das saídas, núcleo sem marcas, estrutura dos ADRs, gatilhos de CI/publicação e W^X do `cpuid`.
- **`tests/unit/`:** maior parte da suíte, com dados falsos de sistema, registro e plugins (rápidos e determinísticos).
- **`tests/integration/`:** leem a máquina real conferindo formato e auto-conferência. *(O benchmark de IA completo não roda na suíte porque aquece todos os chips e disputa a GPU.)*
- **CI (`.github/workflows/tests.yml`):** executa a suíte em Windows e Linux no Python 3.10 e 3.13, além de validar o wheel instalado fora do repositório.

Guias do repositório: [CONTRIBUTING.md](https://github.com/assisjrs/hw-ai-probe/blob/main/CONTRIBUTING.md) · [AGENTS.md](https://github.com/assisjrs/hw-ai-probe/blob/main/AGENTS.md) · [Decisões de arquitetura (ADRs)](https://github.com/assisjrs/hw-ai-probe/blob/main/docs/adr/README.md) · [CHANGELOG.md](https://github.com/assisjrs/hw-ai-probe/blob/main/CHANGELOG.md) · [SECURITY.md](https://github.com/assisjrs/hw-ai-probe/blob/main/SECURITY.md)

<details>
<summary>Estrutura das pastas e empacotamento</summary>

| Caminho | O que é |
|---|---|
| [`hw_ai_probe/console.py`](https://github.com/assisjrs/hw-ai-probe/blob/main/hw_ai_probe/console.py) | Console genérico (`<verb> <resource>`, formatos, erros com dica), reutilizável por quem usa a lib |
| [`hw_ai_probe/commands.py`](https://github.com/assisjrs/hw-ai-probe/blob/main/hw_ai_probe/commands.py) | Comandos do `hw-ai-probe` |
| [`hw_ai_probe/inventory/`](https://github.com/assisjrs/hw-ai-probe/tree/main/hw_ai_probe/inventory) | Coletores (`windows.py`, `linux.py`, `macos.py`), `dxgi.py`, `dxcore.py`, `instructions.py`, `common.py` |
| [`hw_ai_probe/inventory/backends/`](https://github.com/assisjrs/hw-ai-probe/tree/main/hw_ai_probe/inventory/backends) | Plugins (`cuda`, `openvino`, `directml`, `vulkan`, `rocm`, `metal`) e scripts isolados `_measure_cuda.py`, `_measure_openvino.py`, `_measure_directml.py` e `_measure_vulkan.py` |
| [`hw_ai_probe/benchmarks.py`](https://github.com/assisjrs/hw-ai-probe/blob/main/hw_ai_probe/benchmarks.py) | Benchmarks de memória e disco conferidos por `sha256` |
| [`hw_ai_probe/ai.py`](https://github.com/assisjrs/hw-ai-probe/blob/main/hw_ai_probe/ai.py) | Capacidade declarada, benchmark sintético de IA, tokens/s e score |
| [`hw_ai_probe/power.py`](https://github.com/assisjrs/hw-ai-probe/blob/main/hw_ai_probe/power.py) | Detecção da fonte de energia (`ac` vs `battery`) |
| [`hw_ai_probe/contract.json`](https://github.com/assisjrs/hw-ai-probe/blob/main/hw_ai_probe/contract.json) / [`contract.py`](https://github.com/assisjrs/hw-ai-probe/blob/main/hw_ai_probe/contract.py) | Contrato das saídas (campos, tipos e nulabilidade) e validador |
| [`hw_ai_probe/usage.py`](https://github.com/assisjrs/hw-ai-probe/blob/main/hw_ai_probe/usage.py) / [`gpu_usage.py`](https://github.com/assisjrs/hw-ai-probe/blob/main/hw_ai_probe/gpu_usage.py) | Uso ao vivo de sistema e GPUs |
| [`hw_ai_probe/sentinel.py`](https://github.com/assisjrs/hw-ai-probe/blob/main/hw_ai_probe/sentinel.py) | Sentinela de execuções (log JSONL, batimento, saúde e classificação de erros) |
| [`hw_ai_probe/measurements.py`](https://github.com/assisjrs/hw-ai-probe/blob/main/hw_ai_probe/measurements.py) | Leitura e escrita de `measurements.json` em UTC |
| [`hw_ai_probe/processes.py`](https://github.com/assisjrs/hw-ai-probe/blob/main/hw_ai_probe/processes.py) | Árvore de processos |
| [`tests/`](https://github.com/assisjrs/hw-ai-probe/tree/main/tests) | Suíte pytest (`guards/`, `unit/`, `integration/`) |
| [`plugins/hw-ai-probe/`](https://github.com/assisjrs/hw-ai-probe/tree/main/plugins/hw-ai-probe) e [`.claude-plugin/marketplace.json`](https://github.com/assisjrs/hw-ai-probe/blob/main/.claude-plugin/marketplace.json) | O plugin do Claude Code (o manifesto e a skill em `skills/hw-ai-probe/SKILL.md`) e o marketplace que o publica |
| [`plugins/hw-ai-probe/skills/hw-ai-probe/SKILL.md`](https://github.com/assisjrs/hw-ai-probe/blob/main/plugins/hw-ai-probe/skills/hw-ai-probe/SKILL.md) | Skill pronta para carregar em agentes de IA (padrão Agent Skills); cópia idêntica de `hw_ai_probe/agent_skill.md`, que vai no pacote (`get skill`) |

Gerar o wheel localmente:
```bash
python -m pip wheel . --no-deps -w dist      # gera dist/hw_ai_probe-<versão>-py3-none-any.whl
```

</details>

**Licença:** MIT ([LICENSE](https://github.com/assisjrs/hw-ai-probe/blob/main/LICENSE)). Tudo o que a biblioteca chama de terceiros e suas respectivas licenças estão em [THIRD_PARTY_NOTICES.md](https://github.com/assisjrs/hw-ai-probe/blob/main/THIRD_PARTY_NOTICES.md).

---

## Parte 2 — para agentes de IA

### Instalar e verificar
Siga na ordem; a instalação precisa de rede (PyPI), a ferramenta depois não usa.

1. **Já está instalado?** `hw-ai-probe version` respondendo com código 0 e versão 0.3 ou mais nova: pule para o passo 4 (mais antiga: `uv tool upgrade hw-ai-probe`; o `get skill` existe desde a 0.3).
2. **Pré-requisitos:** Python 3.10 ou mais novo (`python --version`; no Linux, `python3 --version`) e o `uv` (`uv --version`) ou o `pipx` (`pipx --version`). Se não houver nenhum dos dois, ou o Python for mais antigo, pergunte ao usuário antes de instalar qualquer coisa (sem um Python adequado, o `uv` baixa um sozinho: isso também é instalar Python). Nunca use `pip install` no Python do sistema.
3. **Instalar** (o mesmo comando no Windows e no Linux):
   ```
   uv tool install hw-ai-probe
   ```
   Sem o uv: `pipx install hw-ai-probe`. Se `hw-ai-probe` não for achado logo depois, chame pelo caminho completo ou, avisando o usuário (muda o PATH dele), rode `uv tool update-shell` (ou `pipx ensurepath`) e abra um terminal novo. Caminho completo: `~/.local/bin/hw-ai-probe` no Linux e `$HOME\.local\bin\hw-ai-probe.exe` no Windows.
4. **Verificar** (leve, não aquece nada): `hw-ai-probe version` (código 0) e `hw-ai-probe get devices -o json` (JSON válido). `warnings` preenchido não é falha: é retrato parcial (comum em sandbox). Não use `run benchmark ai` como teste de instalação.
5. **Instalar a skill:** `hw-ai-probe get skill --file "<destino>"` grava a skill da versão instalada; cria as pastas que faltarem e sobrescreve o arquivo (se ele já existir, pergunte antes: pode ter sido editado). Use sempre `hw-ai-probe`, não `hw`, que pode ser outro programa.
   - Claude Code, para todos os projetos (o padrão, se o usuário não disser): Windows `"$HOME\.claude\skills\hw-ai-probe\SKILL.md"`, Linux `~/.claude/skills/hw-ai-probe/SKILL.md`;
   - Claude Code, só neste projeto: `.claude/skills/hw-ai-probe/SKILL.md` a partir da raiz do projeto;
   - Claude Code, como plugin (pergunte antes: muda a configuração do Claude Code do usuário): `/plugin marketplace add assisjrs/hw-ai-probe` e `/plugin install hw-ai-probe@hw-ai-probe`;
   - outras ferramentas: a pasta de skills de cada uma (`gh skill install assisjrs/hw-ai-probe hw-ai-probe --agent <ferramenta>` já sabe o caminho de muitas).

   Se a ferramenta não enxergar a skill na hora, abra uma sessão nova.
6. **Pergunte antes de:** editar o perfil do shell (autocompletar), gravar a configuração da lib (`set python-search`, `set backend-python`: `~/.hw-ai-probe/config.json`), rodar `run benchmark ai` (aquece todos os chips, um de cada vez: ~1 min numa máquina atual, vários minutos numa GPU fraca) e instalar Python, uv, pipx, PyTorch, OpenVINO, ONNX Runtime com DirectML ou `wgpu`.
7. **Fora do suporte oficial** (macOS, ARM, 32 bits): avise o usuário antes de seguir.

### Como falar com a lib
- Forma: `hw-ai-probe <verbo> <recurso> [nome...] [--opção valor | --flag] [-o table|wide|json] [--no-headers]`; `--opção=valor` vale o mesmo que `--opção valor`, em toda opção, `-o`/`--output` inclusive (`--output=json`). `table` mostra as colunas principais; `wide`, a tabela com todas; `json`, o dado inteiro.
- **Use sempre `-o json`** e leia o dado; os campos são estáveis. A tabela é para pessoas. O JSON sai em ASCII (acentos como `\u00e9`), legível em qualquer terminal ou página de código.
- Nada grava arquivo sem que você diga onde (`--file`, `--folder`, `--log`); sem isso, os comandos só mostram.

### Descobrir
| Comando | Devolve |
|---|---|
| `hw-ai-probe api-resources -o json` | todos os verbos e recursos desta versão, com apelidos e ajuda — comece por aqui |
| `hw-ai-probe explain <recurso> -o json` | o significado de cada campo do recurso (`devices`, `capability`, `usage`, `benchmark`, `runs`, `health`, `config`, `skill`) |
| `hw-ai-probe help`, `hw-ai-probe version` | a lista para pessoas; a versão |

### Recursos
| Comando | Para quê |
|---|---|
| `get devices` / `describe device <id>` | os dispositivos e os backends de cada um |
| `scan devices [--file f.json]` | o inventário completo (esquema `hw-ai-probe/inventory/v3`) |
| `get usage` | o uso agora (memória; CPU; cada GPU e NPU: motor mais ocupado e memória em uso; temperatura, clock e link PCIe) |
| `run benchmark memory [--size-mb N] [--file f.json]` / `run benchmark disk --folder <pasta> [--size-mb N] [--file f.json]` | os testes rápidos, sempre conferidos; com `--file`, gravam o resultado; o `--folder` que não existe é criado (e fica); uma opção de outro benchmark é erro |
| `get capability [id...]` | a capacidade de IA declarada de cada chip (TOPS int8 e fp16, banda, memória para IA; rápido) |
| `run benchmark ai [id...] [--backend <runtime[,runtime]>] [--seconds N] [--file f.json]` | a capacidade medida de cada chip e o score do chip e da máquina (pesado: aquece todos os chips, um de cada vez); `--backend cuda` mede só com esse runtime |
| `get config` / `set backend-python <backend> <python>` / `set python-search <pasta...> [--add]` | onde mora o Python de cada backend (`set backend-python` só aceita um backend que usa um módulo Python, `cuda`, `directml`, `openvino` ou `vulkan`, e um Python que tenha esse módulo) |
| `get skill [--file <caminho>]` | a skill para agentes (o SKILL.md que vai no pacote); com `--file`, grava onde você mandar |
| `get runs --log f.jsonl` / `get health --log f.jsonl` / `logs run <nome> --log f.jsonl [--follow]` | as execuções vigiadas |

<details>
<summary>Exemplos reais em JSON (-o json, cortados)</summary>

```json
// hw-ai-probe get devices -o json
[{"id": "gpu.0", "type": "gpu", "identified": true, "vendor": "NVIDIA", "name": "NVIDIA GeForce RTX 4060 Laptop GPU",
  "model": "pci:10de:28a0", "driver_version": "32.0.16.1060", "memory_mb": 8188, "shared_memory": false,
  "precisions": ["fp32", "fp16", "bf16", "int8", "fp8"],
  "backends": [{"name": "cuda", "index": 0}, {"name": "openvino", "device": "GPU.1"}, {"name": "vulkan", "index": 1}],
  "hint": null, "raw": {"dxgi_index": 1}}, ...]

// hw-ai-probe get usage -o json
[{"device": "memory", "name": "system memory", "utilization_pct": 51.2, "memory_used_mb": 16478, "shared_memory_used_mb": null,
  "memory_mb": 32213, "temperature_c": null, "clock_mhz": null},
 {"device": "gpu.0", "name": "NVIDIA GeForce RTX 4060 Laptop GPU", "utilization_pct": 0.0, "memory_used_mb": 0,
  "shared_memory_used_mb": 0, "memory_mb": 7956, "temperature_c": 53, "clock_mhz": 2010}, ...]

// hw-ai-probe run benchmark ai -o json (uma linha de devices, o machine e um item de tests)
{"devices": [{"device": "gpu.0", "backend": "cuda", "declared_int8_tops": 98.8, "int8_tops": 86.8, "declared_fp16_tops": 49.4,
   "fp16_tops": 24.5, "declared_memory_bandwidth_gb_s": 256.0, "memory_bandwidth_gb_s": 241.9, "memory_mb": 8188, "score": 2234,
   "llm_1_5b_int4_tok_s": 293.2, "llm_3b_int4_tok_s": 146.6, "llm_7b_int4_tok_s": 62.8, "checked": true, ...}, ...],
 "machine": {"best_score": 2234, "best_device": "gpu.0", "total_score": 2943, "total_int8_tops": 99.43, "total_fp16_tops": 30.76,
   "declared_total_int8_tops": 132.92, "declared_total_fp16_tops": 65.35},
 "tests": [{"device": "cpu.0", "backend": "openvino", "test": "matmul 4096", "precision": "fp16", "runs_as": "fp32",
   "throughput_tops": 0.64, "latency_ms": 302.6, "error_pct": 0.0, "checked": true}, ...], ...}

// hw-ai-probe run benchmark memory --size-mb 32 -o json
{"benchmark": "memory", "device": "memory", "result": {"copy_gb_s": 25.887, "read_write_gb_s": 51.774, "block_mb": 32,
 "repetition_count": 1543, "thread_count": 8}, "elapsed_s": 2.05, "checked": true,
 "check": "sha256 of destination equals sha256 of source (32 MB)"}
```

</details>

### Backends: o que cada um exige
Um backend aparece em `backends` do dispositivo quando o que ele exige está instalado (neste Python ou noutro, apontado por `set python-search` / `set backend-python`); sem ele, o `hint` do dispositivo diz o que instalar. Uma GPU que só tem o `vulkan` (que mede só a banda) também traz `hint`: o runtime que lhe daria TOPS e score.

| Backend | Aparece com | Mede a IA (`run benchmark ai`) com |
|---|---|---|
| `cuda` (NVIDIA) | o driver da NVIDIA (traz o `nvidia-smi`; nos drivers antigos do Windows ele fica fora do PATH, em `Program Files\NVIDIA Corporation\NVSMI`, que também é procurada); o PyTorch **não** é preciso para aparecer | PyTorch com CUDA (uma placa antiga pede um build que ainda a suporte: a Maxwell, `sm_50`, roda no `cu126`); abaixo da compute capability 5.3 não há fp16 no chip, e o fp16 roda em fp32 (`fp16_runs_as: fp32`) |
| `openvino` (CPU, GPU e NPU Intel) | o módulo `openvino` | o próprio OpenVINO |
| `directml` (GPUs no Windows) | `onnxruntime` com o `DmlExecutionProvider` | ONNX Runtime com DirectML, NumPy e ONNX (`pip install onnxruntime-directml numpy onnx`): alcança GPUs antigas que o PyTorch e o OpenVINO atuais não suportam (ex.: Haswell, Kepler). Cada teste roda só na GPU (o fallback para a CPU é recusado); sem fp16 no chip, o fp16 roda em fp32 (`fp16_runs_as: fp32`) |
| `vulkan` (GPUs de qualquer fabricante) | o `vulkaninfo` (Vulkan SDK ou driver) | só a banda de memória, com `wgpu` e NumPy (`pip install wgpu numpy`): matriz × vetor num compute shader, conferida contra o NumPy; sem TOPS, então sem score, mas com o teto de tokens/s (ADR-0024) |
| `rocm` (AMD) | o `rocm-smi` | — |
| `metal` (macOS) | o `system_profiler` | — |

Um chip sem backend que mede fica só com a capacidade declarada (`get capability`).

### Esquemas
- **Contrato:** todas as saídas para máquina (`-o json`, arquivos gravados e dicionários da API Python) estão em `hw_ai_probe/contract.json`: cada campo, o tipo e se pode ser `null` ou faltar. **Nomes:** a mesma informação tem o mesmo nome em todo comando; inglês `snake_case`; medida termina na unidade (`_mb`, `_mhz`, `_c`, `_pct`, `_s`, `_gb_s`…; `memory_mb` é sempre um tamanho de memória); contagem termina em `_count`; hora termina em `_at` (ISO 8601 UTC com `Z`); `device` aponta um dispositivo; `problem` diz o que deu errado e `hint` o que fazer.
- **Inventário** (`scan devices`): `{"schema": "hw-ai-probe/inventory/v3", "os": {"system", "release", "machine"}, "devices": [...], "memory": {"memory_mb", "modules": [{"memory_mb", "speed_mhz", "type"}]}, "disks": [{"model", "size_gb", "type", "bus"}], "audio": [{"name", "vendor"}], "warnings": [{"source", "problem", "hint"}]}`. `warnings` vazio = retrato completo (veja **Erros e avisos**).
- **Dispositivo:** `id` (`tipo.número`; entre as GPUs, `gpu.0` é a de mais memória dedicada), `type` (`cpu`, `gpu`, `npu`, `unknown`), `identified` (`false`: o sistema não disse o que é — leia `raw`), `vendor`, `name`, `model` (`pci:<fabricante>:<dispositivo>` no PCI), `driver_version`, `firmware_version`, `memory_mb` (`null` = desconhecida, não zero), `shared_memory` (`true` = GPU ou NPU integrada, usa a memória do sistema; `false` na CPU), `max_pcie_generation` e `max_pcie_lane_count` (o máximo que o chip suporta; a placa-mãe pode ligar menos, o que só o `pcie_lane_count` do `get usage` mostra, sob carga; `null` para chips dentro do processador), `instructions`, `precisions`, `backends` (`[{name, index | device}]`; vazio = nenhum runtime de IA instalado), `hint` (o que instalar; numa GPU só com `vulkan`, que mede só a banda, o runtime que lhe daria TOPS e score), `raw` (o que o sistema disse, sem mexer).
- **Benchmark:** `benchmark`, `device`, `result` (cada nome com a unidade), `elapsed_s`, `checked`, `check`; no disco também `folder` (a pasta do usuário aparece como `~`), `read_mode` (`unbuffered` ou `buffered`) e `note`.
- **Capacidade declarada** (`get capability`): uma linha por chip com `device`, `name`, `declared_int8_tops`, `declared_fp16_tops`, `declared_memory_bandwidth_gb_s`, `declared_source`, `memory_mb` (a memória do chip para IA).
- **Benchmark de IA** (`run benchmark ai`): `{"benchmark", "reference", "devices", "tests", "machine", "elapsed_s", "power_source", "power_profile", "power_profile_source", "checked"}`.
  - `devices`: uma linha por chip com o **declarado e o medido lado a lado** — `declared_int8_tops` × `int8_tops`, `declared_fp16_tops` × `fp16_tops`, `declared_memory_bandwidth_gb_s` × `memory_bandwidth_gb_s` — e `backend` (o runtime que mediu), `memory_mb`, `score`, `llm_<N>b_int4_tok_s`, `fp16_runs_as`, `int8_runs_as`, `transfer_gb_s`, `compile_s`, `startup_s`, `release_s`, `memory_released`, `peak_temperature_c`, `peak_cpu_temperature_c`, `checked`, `check`, `problem`, `hint`.
  - `tests`: um item por teste de cada runtime de cada chip (`device`, `backend`, `test`, `precision`, `runs_as`, `throughput_tops`, `bandwidth_gb_s`, `latency_ms`, `error_pct`, `checked`): serve para ver qual formato e qual runtime combinam com o chip, não para comparar chips.
  - `machine`: `best_score`, `best_device`, `total_score`, `total_int8_tops`, `total_fp16_tops`, `declared_total_int8_tops`, `declared_total_fp16_tops`.
  - `reference`: o chip que vale 1000 pontos.
- **Fonte completa de cada campo:** `hw-ai-probe explain <recurso> -o json` (vem da versão instalada; ganha deste texto se os dois divergirem).
- **Uso:** uma linha por dispositivo (`memory`, `cpu.0`, cada GPU e NPU): `device`, `name`, `utilization_pct`, `memory_used_mb`, `shared_memory_used_mb`, `memory_mb`, `temperature_c`, `clock_mhz`, `pcie_generation`, `pcie_lane_count` (cai em repouso por economia; se fica baixo sob carga, a placa está num slot ou riser mais lento). `null` = o sistema não informa (não é zero). Aqui `memory_mb` é a memória que o sistema deixa os programas usarem (no Windows, a do DXGI: a física menos a reserva do driver), por isso pode ser menor que o `memory_mb` do `get devices`, que é a física; livre agora = `memory_mb − memory_used_mb` desta linha.
- **Execuções** (log JSONL da sentinela): eventos `start`, `process`, `heartbeat`, `end`, `error`, com `event_at`, `run`, `task`, `device`, `pid`, `pid_started_at` e, quando a execução recebeu `sensors`, `temperatures` (`[{device, temperature_c}]` na partida, no fim e nos batimentos a cada `sensors_every_s`). Cada linha de `get runs` (e de `problems` no `get health`): `run`, `status`, `task`, `device`, `started_at`, `elapsed_s`, `expected_s`, `error_class`, `problem` e, com sensores, `peak_temperatures` (o pico de cada dispositivo). `status`: `ok`, `error`, `running`, `stalled` (sem batimento por mais que o `heartbeat_max_s` do início, ou mais de 3× o tempo esperado sem terminar), `lost` (o processo sumiu sem evento de fim; o motivo em `problem`); saúde conta `run_count`, `ok_count`, `error_count`, `running_count`, `stalled_count`, `lost_count`; erros classificados (`out_of_memory`, `timeout`, `device_lost`…).
- **Medidas** (`measurements.json`, esquema `hw-ai-probe/measurements/v2`; pela API Python `measurements`, sem comando): `updated_at` e, por tarefa e dispositivo, `value`, `unit` (varia por tarefa), `quality`, `checked`, `measured_at`, `source`.
- **Horas:** ISO 8601 em UTC com `Z`: `YYYY-mm-ddTHH:MMZ` nas medidas, com os segundos no log das execuções.

### O score de IA
- **Declarada** (`get capability`): o que o chip promete, denso (sem esparsidade), pelo catálogo do runtime, pela conta do driver ou pela estimativa da CPU (núcleos eficientes contam metade; clock base).
- **Medida** (`run benchmark ai`): em cada runtime do chip que sabe medir (hoje PyTorch com CUDA, OpenVINO, ONNX Runtime com DirectML e, só para a banda, Vulkan pelo `wgpu`); o chip fica com o runtime que mediu computação, **todo conferido** e de maior score. Um runtime que só mede a banda (Vulkan) não reprova o chip pelo que não tenta: int8 e fp16 ficam `null`, o `check` diz que ele não os mede e o `hint` diz o que daria TOPS e score ao chip (o runtime de computação que ele lista, ou os que podem medi-lo), menos quando a medida foi pedida só com ele (`--backend vulkan`) (ADR-0024). Computação = o melhor formato que conferiu, em `int8` e `fp16`; banda = matriz × vetor acima do dobro do maior cache, só nos tamanhos cuja medida cabe na RAM livre (senão o chip traz `problem` e `hint`). No CUDA, o `fp16` do chip é o da acumulação em fp32 (o padrão dos frameworks); o modo que acumula em fp16, que o declarado das placas de consumo supõe, aparece só em `tests`.
- **Score do chip:** `1000 × ∛(computação/10 TOPS × banda/100 GB/s × memória/8 GB)`, com `computação` = média geométrica do `int8` e `fp16` conferidos; o eixo da memória é linear até 8 GB e ganha `+1` a cada dobra acima disso (8 GB = 1, 16 GB = 2, 32 GB = 3, 64 GB = 4, 128 GB = 5).
- **Tokens/s (`llm_<N>b_int4_tok_s`, só no `run benchmark ai`; o `get capability` não traz):** `melhor banda conferida (o maior entre memory_bandwidth_gb_s e o teste int4 LLM decode conferido daquele runtime) ÷ (N × 0,5 byte × 1,1)`, exigindo `1 GB` livre na memória do chip. `N` vem da escada `(0.5, 1, 1.5, 3, 7, 14, 32, 70, 120, 235, 405, 671)`, e cada chip traz só a sua faixa de três: os maiores que cabem na sua memória, ou os três menores quando cabem menos (`null` = não cabe ou o chip não tem banda conferida); os outros campos não aparecem. No nome do campo, `0.5` vira `0_5` (`llm_0_5b_int4_tok_s`, `llm_1_5b_int4_tok_s`). Programas reais chegam a 60–85% desse teto.
- **Máquina:** `best_score` é o que uma tarefa sozinha alcança; `total_score` soma por domínio de memória (cada placa dedicada conta à parte; CPU, GPU integrada e NPU dividem a RAM e entra o melhor deles). Compare chips sempre pelo medido.

### Erros e avisos
- **Código 0:** sucesso. **Código 2:** erro esperado, com `{"error": "...", "hint": "o que fazer"}` em `-o json` — **siga o `hint`**. **Código 1:** falha inesperada (com o tipo da exceção).
- `checked: false` num benchmark: a medida falhou na conferência; não use o número (o motivo está em `check`).
- **`warnings`** (no `scan devices`; no `get devices` e no `get usage`, linhas `warning: …` em `stderr`, sem mudar o JSON): uma fonte do sistema falhou ou voltou vazia — `cim`, `cim.gpu`, `dxgi`, `dxcore`, `pdh`, `backend <nome>`, `cpu`, `memory` —, comum em sandbox que bloqueia WMI ou PDH. O retrato está incompleto: não conclua que um dispositivo não existe nem que o uso é zero (sem PDH o uso sai `null`); siga o `hint` só se o dado faltante importar para a tarefa.

### Limites
- A lib não escolhe chip nem roda modelos de IA; quem decide é o programa que a usa.
- A saída nunca traz usuário nem hostname; a pasta pessoal vira `~`.
- Medida de IA só onde há backend que mede (tabela acima); se um teste falhar na conferência, o chip sai com `checked: false` e o score usa só o que conferiu.

### A skill
O [SKILL.md](https://github.com/assisjrs/hw-ai-probe/blob/main/plugins/hw-ai-probe/skills/hw-ai-probe/SKILL.md) traz o protocolo enxuto que o agente carrega (quando usar, fluxo e regras). Ele se basta; esta Parte 2 é o aprofundamento. Ele vai no pacote: `hw-ai-probe get skill` mostra o texto e `--file <caminho>` grava onde a ferramenta do agente procura skills.

### Referência: de onde vêm os dados
- **Windows:** CPU pelo registro e pela API (núcleos de desempenho e eficientes; instruções por `IsProcessorFeaturePresent`, pelo NumPy, se houver, e pelas folhas 1 e 7 do `cpuid` numa página W^X de 24 bytes, que bastam sem o NumPy); driver pelo registro; GPUs pelo CIM, DXGI e DXCore; memória, discos e áudio pelo CIM. Sem CIM (sandbox), as GPUs vêm do DXGI, a NPU do DXCore e a RAM da API direta (discos, módulos e áudio ficam vazios, com aviso `cim`). Sem DXCore (Windows anterior a 2020), a GPU integrada é inferida por menos de 512 MB dedicados com memória compartilhada.
- **Uso ao vivo:** no Windows, todos os dispositivos pelos contadores PDH e pelos plugins (temperatura e clock da NVIDIA); fora do Windows, a CPU por `/proc/stat`, `cpufreq` e `hwmon`, e as GPUs e NPUs pelos plugins (`nvidia-smi` hoje; sem plugin, os campos saem `null`).
- **Linux:** os módulos de memória vêm da tabela DMI que o udev do systemd lê e deixa legível sem root (`/run/udev/data/+dmi:id`, senão `udevadm info`); sem o udev (contêiner, distribuição sem systemd), ficam vazios e a banda declarada da RAM sai `null`. O clock base da CPU vem do `cpufreq`, senão do `@ N GHz` do nome, senão (só em máquina virtual) do `cpu MHz`; firmware raramente é exposto. Uma GPU direto no barramento raiz PCI, sem ponte acima e sem memória própria informada pelo driver, é integrada (`shared_memory: true`), exceto em máquina virtual (ADR-0022).
- **Declarada:** catálogo do runtime (OpenVINO `DEVICE_GOPS`), conta pelo driver (NVIDIA: SMs × clock × taxa densa por SM, pela API do driver) ou estimativa da CPU (núcleos físicos × clock base — no Linux, do `cpufreq`, do `@ N GHz` do nome ou, numa VM, do `cpu MHz` fixo — × operações por ciclo do melhor conjunto de instruções: VNNI, AVX2+FMA, AVX-512, AMX). Banda declarada: placa discreta (clock da memória × barramento) ou RAM (velocidade × 8 bytes por módulo) para CPU, GPU integrada e NPU.
- **Medida:** formatos matmul quadrada, matmul de prefill de LLM, convolução 3×3 e atenção de transformer em fp16; `throughput_tops` é a mediana de 3 janelas e `latency_ms` a mediana de 10 requisições isoladas (3 no DirectML, que mira também GPUs lentas). Cada resultado é conferido contra uma referência na CPU (fp16 e banda por erro relativo; int8 exato no CUDA, por erro de quantização no OpenVINO e pelo máximo e soma de cada linha no DirectML); o que não confere vira `null`. No DirectML, cada teste roda só na GPU (o fallback para a CPU é recusado) e sem cálculo antecipado; uma GPU sem fp16 mede em fp32, e `int8_runs_as` fica `null` (o DirectML não informa) (ADR-0015). Os testes do DirectML não incluem atenção nem int4. O Vulkan só tem os testes de banda, em fp32 (`runs_as: fp32`). O teste de LLM int4 (fora do score) usa pesos de 4 bits no OpenVINO (`runs_as` = `int4` quando o modelo compilado mostra os pesos em int4).
