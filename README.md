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

**Agente de IA?** [Comece aqui](#se-você-é-um-agente-de-ia). **Navegação rápida:** [O que resolve na prática](#o-que-resolve-na-prática) · [Comece em 60 segundos](#comece-em-60-segundos) · [Usando com seu agente de IA](#usando-com-seu-agente-de-ia) · [Score de IA e tokens/s](#score-de-ia-teto-de-tokenss-e-calibração) · [Sentinela e API Python](#sentinela-de-execuções-e-biblioteca-python) · [Segurança e suporte](#segurança-privacidade-e-suporte-oficial) · [Desenvolvimento](#desenvolvimento-e-licença) · [Referência técnica](#referência-técnica)

---

## O que resolve na prática

| Sua dúvida no dia a dia | Comando | O que você descobre |
|---|---|---|
| O que esta máquina tem e qual runtime está pronto? | `hw get devices` | Lista CPU, GPUs e NPU (`cpu.0`, `gpu.0`, `npu.0`), drivers, VRAM e backends ativos (`cuda`, `openvino`, `vulkan`…) — ou `hint` do que instalar |
| Qual LLM cabe aqui e a quantos tokens/s roda? | `hw run benchmark ai` | Calcula `llm_<N>b_int4_tok_s` pela banda real medida para os três maiores tamanhos (de 0,5B a 671B) que cabem na memória de cada chip, com 1 GB de folga para contexto/runtime |
| Meu notebook entrega o que promete no papel? | `hw get capability` vs `hw run benchmark ai` | Compara TOPS declarados e banda teórica contra o que realmente rodou e conferiu em cada chip e em cada runtime |
| Este modelo de verdade roda neste chip e responde certo? | `hw run benchmark custom gpu.0 --input <arquivo> --expected <arquivo> -- <programa>` | Roda o seu programa, confere a resposta e diz o tempo, a RAM e a memória do chip usadas, ou por que falhou |
| O hardware está livre, aquecendo ou gargalado no PCIe? | `hw get usage` | Uso atual de RAM, CPU, GPU e NPU, VRAM dedicada/compartilhada, temperatura, clock e geração/linhas PCIe agora |
| Por que um programa não abre com RAM livre, e quem segura a memória? | `hw get usage` e `hw get processes` | Quanto o sistema ainda pode prometer aos programas (`commit_available_mb`) e os processos que mais seguram memória, com o pico de cada um |
| Que programa está usando a GPU ou a NPU? | `hw get device-processes` | Cada programa em cada chip, com uso e memória dedicada e compartilhada (no Linux, só placas NVIDIA e só a memória) |
| Dois trabalhos pesados cabem juntos no mesmo chip? | `hw run benchmark concurrency gpu.0 --copies 2 --memory-mb 3000` | Roda as cópias em processos próprios, confere cada resultado antes e depois e mostra a vazão somada e a espera |
| Quanto da memória da placa dá para usar? | `hw run benchmark vram` | Enche a placa e lê tudo a cada passo, até a leitura cair (transbordo para a RAM) ou a placa recusar |
| Qual chip comprime vídeo mais rápido? | `hw run benchmark video --folder <pasta>` | Mede H.264, HEVC e AV1 em cada chip com o ffmpeg, com SSIM e MD5 dos quadros |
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
| Fixar uma versão (a 0.x pode mudar entre versões menores) | `uv tool install "hw-ai-probe==<versão>"` |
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
hw get processes                                  # os programas que mais seguram memória agora
hw get device-processes                           # os programas que usam cada GPU e NPU agora

# Degrau 3 — carga real (~1 min na tomada para IA; segundos para RAM/disco)
hw run benchmark ai                               # TOPS medidos, banda, LLM tok/s e score (evite com GPU em uso)
hw run benchmark concurrency gpu.0                 # quantos trabalhos cabem juntos no chip e como ele se divide
hw run benchmark vram                             # memória que a placa entrega de verdade, antes de transbordar para a RAM
hw run benchmark image                            # quadros/s de efeitos de imagem sem IA
hw run benchmark video --folder <pasta>           # quadros/s para comprimir e ler vídeo (precisa do ffmpeg; ~200 MB na pasta, só durante a medida)
hw run benchmark memory                           # GB/s de cópia em RAM, conferido por sha256
hw run benchmark disk --folder <pasta>            # MB/s de escrita/leitura sem cache do SO, conferido (cria a pasta se faltar)
```

![Capacidade declarada, TOPS medidos e score de IA](https://raw.githubusercontent.com/assisjrs/hw-ai-probe/main/docs/img/benchmark-ai.png)

### Testar um programa seu (um modelo de verdade)

O `run benchmark custom` roda um programa que você indica, com a sua entrada, e confere a resposta. A biblioteca não conhece a tarefa nem o modelo.

```bash
hw run benchmark custom gpu.1 --input audio.wav --expected texto.txt --compare words --min-similarity-pct 90 \
   -- python transcrever.py --device '{openvino}'
```

- **Entrada e resposta:** a entrada vai no fim do comando, ou onde estiver `{input}`. A resposta é o que o programa imprime; se ele grava um arquivo, use `--answer <arquivo>` e `{answer}` no comando.
- **Como conferir:** `--compare text` (padrão, só ignora o espaçamento), `words` (ignora maiúsculas e pontuação, bom para transcrição) ou `exact` (bytes iguais), com `--min-similarity-pct` para dizer quanto basta (100 se você não disser). Para imagem ou voz, `--checker "python comparar.py"` roda um programa seu, que recebe a resposta e a esperada e imprime a semelhança, de 0 a 100, na última linha.
- **O chip:** quem o usa é o programa. Ele recebe o nome do chip em cada runtime, em `{cuda}`, `{openvino}`, `{device}`… ou nas variáveis `HW_AI_PROBE_DEVICE` e `HW_AI_PROBE_DEVICE_<BACKEND>`. Se a linha do chip em `usage` ficou parada, o programa rodou em outro lugar.
- **O resultado:** `status` (rodou ou falhou, com `error_class` e `problem`), `checked` (a resposta bateu), `run_s` (com o tempo de carregar o modelo), `reported_work_s` (só o trabalho, se o programa gravar os segundos no arquivo indicado em `HW_AI_PROBE_WORK_TIME_FILE`), `process_memory_mb`, `device_memory_mb` e o uso de cada dispositivo durante a execução. Passado o `--timeout-s` (600 s se você não disser), o programa é encerrado.

### Autocompletar no terminal (Tab, opcional)

Altera o perfil do seu shell; faça só se quiser. O Tab completa o verbo, o recurso, os nomes fixos (`run benchmark ai|concurrency|custom|disk|image|memory|video|vram`),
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

### Se você é um agente de IA

Siga na ordem. A instalação precisa de rede (PyPI); depois disso a ferramenta não usa rede. Use sempre o nome `hw-ai-probe` (`hw` é só um atalho e pode ser outro programa na máquina).

1. **Veja se já está instalado:** `hw-ai-probe version`. Se responder, pule para o passo 3.
2. **Instale**, perguntando antes ao usuário: `uv tool install hw-ai-probe` ou `pipx install hw-ai-probe`; dentro de um ambiente virtual, `pip install hw-ai-probe`. Nunca use `pip install` no Python do sistema. Precisa de Python 3.10 ou mais novo. Se o comando não for achado logo depois, chame-o pelo caminho completo: `~/.local/bin/hw-ai-probe` no Linux, `$HOME\.local\bin\hw-ai-probe.exe` no Windows.
3. **Confira com algo leve:** `hw-ai-probe get devices -o json` deve devolver JSON válido. Não use `run benchmark ai` como teste de instalação: ele aquece todos os chips.
4. **Configure-se:** `hw-ai-probe get skill` imprime o protocolo de uso; leia e siga. Para deixá-lo instalado na sua ferramenta, grave-o na sua pasta de skills com `hw-ai-probe get skill --file <pasta de skills>/hw-ai-probe/SKILL.md` (no Claude Code, `~/.claude/skills/hw-ai-probe/SKILL.md`); o comando sobrescreve o arquivo, então pergunte antes se ele já existir. Se a skill não aparecer na hora, abra uma sessão nova.
5. **Aprenda o resto com a própria ferramenta:** `hw-ai-probe api-resources -o json` lista os comandos e as opções, e `hw-ai-probe explain <recurso> -o json` diz o que cada campo significa. Use sempre `-o json`.

### Como conectar (zero servidor MCP, zero daemon)

1. **Zero configuração (só no `PATH`):** com o pacote instalado, basta pedir ao agente — ele descobre todos os verbos, recursos e campos sozinho via `hw-ai-probe api-resources -o json` e `hw-ai-probe explain <recurso> -o json`.
2. **Com a skill inclusa:** o [SKILL.md](https://github.com/assisjrs/hw-ai-probe/blob/main/plugins/hw-ai-probe/skills/hw-ai-probe/SKILL.md) faz o agente seguir desde o início as regras de leitura (`null` vs `0`, `checked: false`, `battery`, `warnings`). Ela se basta: manda o agente perguntar à própria ferramenta o que cada comando e cada campo significa. Jeitos de instalar:
   - **No Claude Code, como plugin:** o repositório também é um marketplace de plugins. Dentro do Claude Code (no terminal ou na aba Code do app), rode `/plugin marketplace add assisjrs/hw-ai-probe` e depois `/plugin install hw-ai-probe@hw-ai-probe`; no app do Claude, o mesmo pelo menu **Configurações → Plugins → Adicionar → Adicionar marketplace**, com `assisjrs/hw-ai-probe`. A skill fica disponível como `/hw-ai-probe:hw-ai-probe` e o Claude a usa sozinho quando a conversa pede (o comando `hw-ai-probe` precisa estar instalado). Para atualizar: `/plugin marketplace update hw-ai-probe`;
   - **Pelo GitHub, em outras ferramentas:** `npx skills add assisjrs/hw-ai-probe` ou `gh skill install assisjrs/hw-ai-probe hw-ai-probe` (a skill segue o padrão Agent Skills; só a pasta dela é copiada);
   - **Offline, pelo pacote instalado:** `hw-ai-probe get skill --file <pasta de skills da sua ferramenta>/hw-ai-probe/SKILL.md` (no Claude Code, `~/.claude/skills/hw-ai-probe/SKILL.md` para todos os projetos ou `.claude/skills/hw-ai-probe/SKILL.md` na raiz de um projeto); nada é gravado fora do caminho que você der;
   - **Sem instalar nada:** peça ao agente para rodar `hw-ai-probe get skill` e seguir o texto.

**Exemplos do que pedir ao seu agente:**
> *"Rode `hw-ai-probe get devices -o json` e `hw-ai-probe get usage -o json` para ver o que esta máquina tem disponível agora e qual runtime está pronto."*
>
> *"Meça a capacidade real com `hw-ai-probe run benchmark ai -o json` e me diga qual tamanho de LLM em int4 cabe com folga e quantos tokens/s esperar."*

---

## Score de IA, teto de tokens/s e calibração

O benchmark de IA traduz métricas de hardware para decisões práticas, mantendo uma régua fixa para comparar máquinas antigas, atuais e futuras:

- **Tokens por segundo (`llm_<N>b_int4_tok_s`):** para gerar cada token, um LLM lê todos os pesos da memória uma vez — logo o teto teórico é `melhor banda conferida ÷ tamanho dos pesos em int4` (o maior valor entre `memory_bandwidth_gb_s` e o teste `int4 LLM decode` conferido daquele runtime, quando houver), reservando **1 GB de folga** para contexto KV, ativações e runtime. Os tamanhos vão de 0,5B a 671B (0,5, 1, 1,5, 3, 7, 14, 32, 70, 120, 235, 405 e 671), e cada chip mostra uma **faixa de três**: os três maiores que cabem na sua memória (uma placa de 2 GB mostra 0,5B, 1B e 1,5B; uma de 24 GB, 7B, 14B e 32B). Quando cabem menos de três, a faixa é a dos três menores e os que não cabem saem `null`; sem banda conferida (o chip não foi medido), a faixa sai toda `null`. A tabela ganha uma coluna para cada tamanho que algum chip tem. Na prática, inferência real em `llama.cpp`, Ollama ou OpenVINO GenAI costuma atingir **60–85%** desse teto.
- **Score do chip:** combina **computação** (média geométrica de `int8` e `fp16` medidos no chip), **banda de memória** (matriz × vetor) e **memória útil para IA** (linear até 8 GB e `+1` ponto a cada dobra acima disso: 8 GB = 1, 16 GB = 2, 32 GB = 3, 64 GB = 4, 128 GB = 5, para valorizar modelos maiores sem deixar 128 GB de RAM lenta vencer uma GPU rápida). O chip de referência (**10 TOPS, 100 GB/s, 8 GB**) vale **1000**, sem teto: `1000 × ∛(computação/10 TOPS × banda/100 GB/s × memória/8 GB)`.
- **Score da máquina:** informa `best_score` (o que uma única tarefa alcança no melhor chip) e `total_score` (capacidade paralela somada por **domínio de memória**: cada GPU dedicada conta à parte; entre CPU, GPU integrada e NPU, que dividem a RAM, entra o melhor).
- **Conferência e fonte de energia:** resultados que falham na verificação contra a CPU saem com `checked: false` e não pontuam; notebooks na bateria (`power_source: battery`) exibem aviso porque costumam medir 30–60% menos. O resultado também diz o perfil de energia (`power_profile`: o plano do Windows ou o perfil do Linux) e, por chip, a maior temperatura durante a medida (`peak_temperature_c` do chip e `peak_cpu_temperature_c` da CPU): um chip perto do limite reduz o clock e mede menos.

### Calibração contra o Geekbench AI (2026-12-12)

Os pontos absolutos não são idênticos aos do Geekbench AI (que executa modelos completos), mas a **proporção entre os chips** bate de perto. Comparação das medianas públicas do [Geekbench Browser](https://browser.geekbench.com/search?k=ai&q=Core+Ultra+7+155H) para o Core Ultra 7 155H via OpenVINO (CPU: 30 resultados; Arc integrada: 35; NPU: 82) contra o `hw-ai-probe` (base NPU = `1,00`):

| Chip | Geekbench AI quantizado | `hw-ai-probe` int8 | Geekbench AI meia precisão | `hw-ai-probe` fp16 |
|---|---:|---:|---:|---:|
| NPU | 13.394 → `1,00` | 4,75 TOPS → `1,00` | 8.670 → `1,00` | 2,83 TOPS → `1,00` |
| Arc integrada | 18.713 → `1,40` | 6,86 TOPS → `1,44` | 12.396 → `1,43` | 3,21 TOPS → `1,13` |
| CPU | 6.421 → `0,48` | 2,51 TOPS → `0,53` | 2.668 → `0,31` | 0,75 TOPS → `0,27` |

A ferramenta também evidencia o peso do runtime no mesmo chip: uma placa NVIDIA medida pelo caminho genérico do DirectML rende fração do que entrega via CUDA — exatamente como acontece no Geekbench ao comparar caminhos genéricos/DirectML contra CUDA nativo. Pelo OpenVINO, que é feito para GPUs Intel, ela só é medida se você pedir com `--backend openvino`, e o resultado avisa que não representa a placa ([ADR-0035](docs/adr/0035-runtime-so-mede-chip-para-o-qual-foi-feito.md)).

### Dúvidas rápidas sobre os números

- **Por que o valor medido é menor que o declarado?** O declarado é pico teórico em catálogo/driver; o medido reflete carga densa real, limite térmico/elétrico da máquina e o caminho do runtime ativo.
- **Por que uma GPU de 8 GB não traz `llm_14b_int4_tok_s`?** Pesos int4 de 14B (~7,7 GB) mais 1 GB de folga mínima ultrapassam 8 GB — o modelo não caberia inteiro na VRAM com espaço para contexto. A faixa dessa placa termina no maior que cabe: 1,5B, 3B e 7B. Cada chip traz só os campos da sua faixa; um tamanho ausente está fora dela.
- **Por que apareceu `warning:` antes da tabela?** Em ambientes restritos (como sandboxes), o WMI ou os contadores PDH podem ser bloqueados pelo sistema; o comando avisa em `stderr` para que você saiba que o retrato está parcial, sem corromper o JSON.
- **Posso comparar medidas feitas na bateria?** Evite: observe `power_source` na saída e ligue o notebook na tomada para comparações justas. Compare também `power_profile` (no Windows, "Equilibrado" × "Alto desempenho" muda o clock; o "modo de energia" do Windows 11, o controle deslizante sobre o plano, ainda não é lido) e as temperaturas de pico de cada chip (no Windows, a da CPU é a zona térmica ACPI mais quente, que pode não ser o próprio chip).
- **Posso medir com a tela apagada?** No Windows, evite. Quando o notebook entra em espera moderna, os programas continuam rodando, mas a GPU integrada pode aparecer com 0% de uso em plena carga, e trabalhos que dividem uma GPU podem ficar mais lentos. O campo `screen_state` de cada benchmark diz se a tela estava ligada (`on`) ou apagada (`off`), no Windows e no Linux, e o comando avisa quando ela estava apagada.

---

## Sentinela de execuções e biblioteca Python

Para pipelines, agendadores ou treinos demorados, a **Sentinela** grava eventos auditáveis em JSONL (`start`, `process`, `heartbeat`, `end`, `error`), confere se o PID original ainda está vivo (validando a hora de nascimento do processo para evitar falsos positivos quando o Windows reaproveita PIDs) e classifica erros comuns pela saída. Com `memory=run_memory.watcher(inv)`, guarda também o pico de memória de cada execução: a RAM do programa (`process_memory_mb`) e a memória do chip (`device_memory_mb`), em `get runs -o json` ([ADR-0034](https://github.com/assisjrs/hw-ai-probe/blob/main/docs/adr/0034-pico-de-memoria-das-execucoes.md)).

![Sentinela de execuções e benchmark de memória](https://raw.githubusercontent.com/assisjrs/hw-ai-probe/main/docs/img/sentinela-benchmark.png)

O nome da execução (`job-01` no exemplo) é escolhido por quem a inicia e vai em todos os eventos, inclusive o de erro: use-o para ligar os seus registros aos do log. Cada execução precisa de um nome próprio, por exemplo um UUID: dois usos do mesmo nome no mesmo log viram uma execução só.

Tudo o que o console oferece também pode ser importado direto em Python (e `python -m hw_ai_probe` equivale ao comando `hw-ai-probe`):

```python
from hw_ai_probe import benchmark_process, benchmarks, custom, measurements, run_memory, sentinel, usage
from hw_ai_probe.inventory import collect

inv = collect()                                      # dicionário completo (schema hw-ai-probe/inventory/v3)
now = usage.read()                                   # leitura atual de memória, CPU, GPUs e NPU
fits = usage.free_for_programs_mb()                  # MB que um programa novo ainda consegue (o menor entre RAM e commit livres)
ram = benchmarks.memory(size_mb=64)                  # cópia em RAM validada por sha256
# disk = benchmarks.disk("/caminho/da/pasta")        # leitura sem cache (unbuffered) + sha256

# Rodar um programa seu num chip e conferir a resposta (os campos: hw-ai-probe explain benchmark):
# r = custom.measure(inv, ["python", "transcrever.py", "--device", "{openvino}"], "texto.txt", device="gpu.1", input="audio.wav",
#                    compare="words", min_similarity_pct=90, timeout_s=300)   # r["status"], r["checked"], r["result"]["run_s"]…

# Qualquer benchmark em um processo separado: se o chip travar, o seu programa não trava junto. Mesmos nomes e opções do comando:
# r = benchmark_process.run("ai", ["gpu.0"], {"seconds": 1}, timeout_s=900)   # o dicionário do -o json; erro ou tempo esgotado: Error com hint

# Vigiar um comando externo ou bloco Python no log auditável:
# sentinel.watch_process("runs.jsonl", "job-01", ["python", "train.py"], expected_s=60, timeout_s=600)
with sentinel.Run("runs.jsonl", "job-01", task="embed", device="gpu.0", expected_s=30,
                  sensors=lambda: usage.temperatures(inventory=inv),           # opcional: temperaturas no log e o pico no health
                  memory=run_memory.watcher(inv)) as run:                      # opcional: pico de RAM e de memória do chip
    run.heartbeat("batch 1/4")

runs = sentinel.health("runs.jsonl")                 # ok, error, running, stalled ou lost
one = sentinel.state(sentinel.events("runs.jsonl", "job-01"))   # uma execução só (no console: get runs job-01 --log runs.jsonl)
history = measurements.load("measurements.json")     # lê/registra histórico por tarefa (measurements/v2)
```

---

## Segurança, privacidade e suporte oficial

- **Zero rede:** nenhum módulo importa bibliotecas de rede (garantido por guarda automática em `tests/guards/test_no_network.py`).
- **Telemetria dos runtimes desligada:** alguns runtimes de IA têm telemetria própria; o OpenVINO e as versões atuais do ONNX Runtime, por exemplo, tentam mandar dados de uso pela internet assim que são importados. A lib desliga essa telemetria pelo mecanismo oficial de cada runtime: toda sonda e medida roda com `OPENVINO_TELEMETRY_OPTOUT=1` e `ORT_DISABLE_TELEMETRY=1` (sem trocar o valor se você já definiu a variável), e o script de medida do DirectML chama `disable_telemetry_events()` do ONNX Runtime antes de cada sessão ([ADR-0023](https://github.com/assisjrs/hw-ai-probe/blob/main/docs/adr/0023-telemetria-dos-runtimes-desligada.md)). Fora da lib, nos seus próprios programas, o runtime segue a configuração dele.
- **Somente leitura por padrão:** comandos só gravam em disco quando você informa `--file`, `--folder`, `--log` ou altera a configuração em `~/.hw-ai-probe/config.json` (`HW_AI_PROBE_CONFIG`).
- **Saída pronta para colar:** nomes de usuário e computador são omitidos e a pasta pessoal vira `~` em toda saída, incluindo erros (`common.sanitize`, [ADR-0012](https://github.com/assisjrs/hw-ai-probe/blob/main/docs/adr/0012-saida-sem-dados-pessoais.md)).
- **Execução segura:** sondas externas rodam com `python -I` e timeout; no Windows x64, a leitura de instruções `cpuid` usa página W^X (gravável ou executável, nunca ambas ao mesmo tempo — [ADR-0009](https://github.com/assisjrs/hw-ai-probe/blob/main/docs/adr/0009-instrucoes-da-cpu.md)). Veja [SECURITY.md](https://github.com/assisjrs/hw-ai-probe/blob/main/SECURITY.md) para detalhes e relato de vulnerabilidades.

**Suporte oficial ([ADR-0019](https://github.com/assisjrs/hw-ai-probe/blob/main/docs/adr/0019-windows-e-linux-iguais.md)):** **Windows (x86-64)** e **Linux (x86-64)**, no mesmo nível (no Linux, CPU, GPU e NPU via `/proc` e `/sys`; nos dois, uso ao vivo de CPU, memória e GPUs com plugin). macOS, ARM e 32 bits não têm suporte oficial por enquanto (o macOS retorna inventário básico sem discos, áudio ou Neural Engine, mais o uso de memória e o vigia de execuções, sem garantias; em ARM o pacote é o mesmo, e a suíte de testes também roda em Windows ARM, Linux ARM e macOS).

---

## Referência técnica

A ferramenta se explica sozinha, na versão instalada: `hw-ai-probe api-resources -o json` lista os comandos e as opções, `hw-ai-probe explain <recurso> -o json` diz o que cada campo significa e `hw-ai-probe get skill` traz o protocolo para agentes de IA. Para ir além (o que cada backend exige, como cada número é declarado e medido, de onde vêm os dados e exemplos reais em JSON), veja a [referência técnica](https://github.com/assisjrs/hw-ai-probe/blob/main/docs/reference.md).

---

## Desenvolvimento e licença

```bash
python -m pytest tests -q                 # suíte completa: guardas, unidade, integração
python -m pytest tests/guards -q          # só as guardas
```

**A versão instalada está sã nesta máquina?** O smoke test vem com a lib e serve em qualquer máquina, até só com CPU: o que ela não tem sai como `SKIP`, com o motivo. Leva cerca de um minuto, não usa a rede e apaga o que criou. O resultado não tem dados pessoais e pode ser colado numa issue; a `fingerprint` é igual em todo computador com o mesmo pacote:

```bash
hw run smoke-test                      # o que já funcionava continua, e o que entrou funciona
hw run smoke-test --heavy              # também os benchmarks: cada chip com runtime precisa dar resultado (minutos)
```

Na 0.7.0 e anteriores, ou se o comando nem abrir, baixe o [smoke.py](https://raw.githubusercontent.com/assisjrs/hw-ai-probe/main/hw_ai_probe/smoke.py) e rode `python smoke.py --python <python>`, com o Python em que a lib está instalada.

Como contribuir e as regras do projeto: [CONTRIBUTING.md](https://github.com/assisjrs/hw-ai-probe/blob/main/CONTRIBUTING.md) · [AGENTS.md](https://github.com/assisjrs/hw-ai-probe/blob/main/AGENTS.md) · [Decisões de arquitetura (ADRs)](https://github.com/assisjrs/hw-ai-probe/blob/main/docs/adr/README.md) · [CHANGELOG.md](https://github.com/assisjrs/hw-ai-probe/blob/main/CHANGELOG.md) · [SECURITY.md](https://github.com/assisjrs/hw-ai-probe/blob/main/SECURITY.md)

**Licença:** MIT ([LICENSE](https://github.com/assisjrs/hw-ai-probe/blob/main/LICENSE)). Tudo o que a biblioteca chama de terceiros e suas respectivas licenças estão em [THIRD_PARTY_NOTICES.md](https://github.com/assisjrs/hw-ai-probe/blob/main/THIRD_PARTY_NOTICES.md).
