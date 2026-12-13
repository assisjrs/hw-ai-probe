# hw-ai-probe

*Regras para quem muda o código (pessoas e IAs): [AGENTS.md](https://github.com/assisjrs/hw-ai-probe/blob/main/AGENTS.md). Licença: MIT ([LICENSE](https://github.com/assisjrs/hw-ai-probe/blob/main/LICENSE)); terceiros:
[THIRD_PARTY_NOTICES.md](https://github.com/assisjrs/hw-ai-probe/blob/main/THIRD_PARTY_NOTICES.md).*

## Parte 1 — para pessoas

### O que é
Uma biblioteca e um console que dizem **o que a máquina tem para rodar IA e quanto ela rende**: CPU, GPUs, NPUs, memória, discos e
áudio, com fabricante, nome comercial, modelo, versões, instruções aceitas e as formas de rodar IA em cada dispositivo (CUDA,
OpenVINO, DirectML, Vulkan, ROCm, Metal); o uso ao vivo de cada dispositivo; testes rápidos de memória e disco que se conferem
sozinhos; a **capacidade de IA de cada chip** (os TOPS declarados e os medidos, a banda de memória) com um **score** do chip e da
máquina; e a vigilância de execuções longas (travadas, perdidas, com erro). Tudo sai em JSON.

Ela **mede e não decide**: escolher onde e quando rodar cada tarefa é trabalho de quem a usa
(um agendador, por exemplo). Ela também **não conhece tarefas nem modelos de IA**: só o hardware.

### Para quem
- **Agendadores e ferramentas** que precisam saber em que chip rodar IA (como biblioteca Python ou pelo console).
- **Agentes de IA** que vão operar a máquina: o console diz tudo o que existe (`api-resources -o json`) e o que cada campo significa
  (`explain`). A Parte 2 é para eles.
- **Pessoas** que querem um retrato rápido e honesto do hardware de uma máquina, sem marca no meio (dispositivos por tipo:
  `cpu.0`, `gpu.0`, `npu.0`).

### Instalar
Python 3.10 ou mais novo. O núcleo não tem dependências.
```
pip install hw-ai-probe                    # do PyPI (depois da primeira publicação)
pip install -e <pasta do hw-ai-probe>      # ou, de uma cópia do repositório, em modo editável
hw-ai-probe version
hw version                                 # o mesmo comando, pelo apelido curto
```
Os dois comandos, `hw-ai-probe` e `hw`, fazem exatamente a mesma coisa.
Os backends de IA (OpenVINO, ONNX Runtime…) são opcionais e descobertos na hora. Se um deles mora noutro ambiente Python:
```
hw-ai-probe set python-search <pasta dos ambientes>      # testa cada ambiente da pasta (ou: set backend-python openvino <python>)
hw-ai-probe get config
```
**Suporte oficial:** o **Windows** (x86-64) é o sistema principal e o **Linux** (x86-64) o segundo; os testes e as correções seguem
essa ordem. Linux: CPU, GPU e NPU pelo `/proc` e `/sys`; uso ao vivo da CPU, da memória e das placas que um plugin lê. O macOS, o
ARM, os 32 bits e outros **não têm suporte oficial por enquanto**: o que já funciona fica (o macOS dá um inventário básico, sem
discos, áudio e Neural Engine), mas não é testado nem garantido.

### Usar
```
hw-ai-probe help                                   # os comandos
hw-ai-probe get devices                            # os dispositivos (-o wide: todas as colunas; -o json: o dado)
hw-ai-probe describe device gpu.0                  # tudo sobre um dispositivo
hw-ai-probe scan devices --file inventario.json    # o inventário completo, gravado onde você mandar (sem --file, só mostra)
hw-ai-probe get usage                              # o uso agora: memória, CPU e cada GPU/NPU, com temperatura e clock
hw-ai-probe run benchmark memory                   # GB/s de cópia em memória, conferido pelo sha256
hw-ai-probe run benchmark disk --folder D:/temp    # MB/s de escrita e leitura sem o cache do sistema, conferido
hw-ai-probe get capability                         # os TOPS e a banda que cada chip promete (rápido: nada roda nos chips)
hw-ai-probe run benchmark ai                       # mede cada chip (int8, fp16, banda) e dá o score do chip e da máquina (~1 min)
hw-ai-probe get health --log runs.jsonl            # execuções com erro, travadas ou perdidas (get runs, logs run <nome>)
```
O mesmo pela biblioteca: `from hw_ai_probe.inventory import collect_inventory` (o inventário em dicionário), `from hw_ai_probe import
benchmarks` (`memory()`, `disk(folder)`), `usage`, `gpu_usage` (o uso ao vivo), `sentinel` (vigiar um processo), `measurements` (o arquivo
de medidas). `python -m hw_ai_probe` é o mesmo que `hw-ai-probe`.

### O score de IA
Um número por chip e dois para a máquina, para comparar hardware para IA, em qualquer máquina (antiga ou futura):
- **Tokens por segundo:** a expectativa (o teto) de um LLM de 3B, 7B, 14B, 32B e 70B parâmetros em int4 em cada chip, pela banda
  medida — e `null` onde o modelo não cabe.
- **Score do chip:** junta os dois gargalos da IA, a **computação** (multiplicação de matrizes em int8 e fp16, medida no chip) e a
  **memória** (a banda, que limita um LLM gerando texto, e o tamanho, que diz o maior modelo que cabe). Um chip igual à referência
  (10 TOPS, 100 GB/s, 8 GB) vale **1000**; o dobro em tudo vale 2000, um oitavo vale 125. Não tem teto.
- **Score da máquina:** o **melhor chip** (o que uma tarefa sozinha alcança) e a **soma** do que a máquina aguenta em paralelo, por
  domínio de memória: cada placa dedicada conta à parte e, de CPU, GPU integrada e NPU (que dividem a RAM), conta o melhor.
- **Fonte de energia** (`power_source`): tomada (`ac`) ou bateria (`battery`); na bateria, um notebook mede 30–60% menos, e o
  comando avisa.
- Só conta o que foi medido e conferido: o chip sem runtime de IA ou com a conta errada fica sem score, com o motivo e a dica.
O método inteiro está na Parte 2 (O score de IA).

### Estrutura das pastas
| Caminho | O que é |
|---|---|
| `hw_ai_probe/console.py` | o console genérico (verbo, recurso, formatos, erros com dica); genérico: quem usa a lib pode aproveitá-lo |
| `hw_ai_probe/commands.py` | os comandos do `hw-ai-probe` (cada um devolve o dado; o console formata) |
| `hw_ai_probe/inventory/` | o inventário: `windows.py`, `linux.py`, `macos.py` (um coletor por sistema), `dxgi.py` e `dxcore.py` (Windows), `instructions.py` (instruções da CPU), `common.py` (o que é comum e a configuração) |
| `hw_ai_probe/inventory/backends/` | um plugin por backend de IA: `cuda`, `openvino`, `directml`, `vulkan`, `rocm`, `metal`; `_measure_cuda.py` e `_measure_openvino.py` são as medições de IA que rodam no Python do runtime |
| `hw_ai_probe/benchmarks.py` | os testes rápidos de memória e disco |
| `hw_ai_probe/ai.py` | a capacidade de IA de cada chip (declarada e medida) e o score |
| `hw_ai_probe/contract.json`, `contract.py` | o contrato das saídas (cada campo, tipo e null) e o validador |
| `hw_ai_probe/usage.py`, `gpu_usage.py` | o uso ao vivo (todos os dispositivos; e a GPU pelos plugins) |
| `hw_ai_probe/sentinel.py` | a vigilância de execuções (log JSONL, batimento, saúde) |
| `hw_ai_probe/measurements.py` | o arquivo de medidas (`measurements.json`) e as datas em UTC |
| `hw_ai_probe/processes.py` | a árvore de processos (quem é filho de quem) |
| `tests/` | os testes (pytest): `guards/` (rodam primeiro), `unit/`, `integration/` |
| `SECURITY.md` | como relatar uma vulnerabilidade e o que quem avalia a segurança precisa saber da lib |
| `CONTRIBUTING.md` | como contribuir: aponta para o `AGENTS.md`, os testes e o processo de commit, CHANGELOG e ADR |
| `AGENTS.md` | as regras para quem muda o código (pessoa ou agente de IA); `CLAUDE.md`, `GEMINI.md` e `.github/copilot-instructions.md` só apontam para ele |
| `docs/adr/` | as decisões de arquitetura: contexto, decisão, alternativas e a evidência medida |
| `CHANGELOG.md` | o que mudou em cada versão |
| `SKILL.md` | a skill para um agente de IA usar a lib |

### Testes
```
python -m pytest tests -q                 # tudo, nesta ordem: guardas, unidade, integração (~20 s)
python -m pytest tests/guards -q         # só as guardas (menos de 1 s)
```
| Pasta | O que tem |
|---|---|
| `tests/guards/` | rodam primeiro: o pacote (versão, comandos, Python mínimo, avisos de terceiros de cada plugin), nada de rede, o contrato das saídas (nomes e tipos de cada campo), nenhuma marca no código do núcleo, os ADRs (números, status, referências), os gatilhos do CI e da publicação, a página do cpuid sem W+X |
| `tests/unit/` | a maior parte: cada função com dados falsos (sistema, registro, plugins), rápidos e iguais em qualquer máquina |
| `tests/integration/` | leem a máquina de verdade (inventário, contadores, memória, disco, pids); conferem só o formato e a conferência, porque o resultado varia por máquina |

No GitHub, o CI (`.github/workflows/tests.yml`) roda a suíte no Windows e no Linux, no Python 3.10 (o mínimo) e no 3.13.

O benchmark de IA completo não entra na suíte: ele aquece todos os chips e disputa a GPU com qualquer outro programa que a esteja usando.

### Montar o pacote
```
python -m pip wheel . --no-deps -w dist      # gera dist/hw_ai_probe-<versão>-py3-none-any.whl
```

### Implantar
Numa máquina nova: instale o Python 3.10+, depois o pacote (`pip install <arquivo .whl>` ou `pip install -e <pasta>`), rode
`hw-ai-probe get devices` para conferir e, se os backends de IA estiverem noutros ambientes, `hw-ai-probe set python-search <pasta>`. Não há
serviço para subir: a lib roda quando é chamada.

### Licença
MIT ([LICENSE](https://github.com/assisjrs/hw-ai-probe/blob/main/LICENSE)). O que a lib chama de terceiros, com a licença de cada um: [THIRD_PARTY_NOTICES.md](https://github.com/assisjrs/hw-ai-probe/blob/main/THIRD_PARTY_NOTICES.md).

## Parte 2 — para agentes de IA

### Como falar com a lib
- Forma: `hw-ai-probe <verbo> <recurso> [nome...] [--opção valor | --flag] [-o table|wide|json] [--no-headers] [-- comando...]`.
- **Use sempre `-o json`** e leia o dado; os campos são estáveis. A tabela é para pessoas.
- Nada grava arquivo sem que você diga onde (`--file`, `--folder`, `--log`); sem isso, os comandos só mostram.

### Descobrir
| Comando | Devolve |
|---|---|
| `hw-ai-probe api-resources -o json` | todos os verbos e recursos desta versão, com apelidos e ajuda — comece por aqui |
| `hw-ai-probe explain <recurso> -o json` | o significado de cada campo do recurso (`devices`, `capability`, `usage`, `benchmark`, `runs`, `health`, `config`) |
| `hw-ai-probe help`, `hw-ai-probe version` | a lista para pessoas; a versão |

### Recursos
| Comando | Para quê |
|---|---|
| `get devices` / `describe device <id>` | os dispositivos e os backends de cada um |
| `scan devices [--file f.json]` | o inventário completo (esquema `hw-ai-probe/inventory/v3`) |
| `get usage` | o uso agora (memória; CPU; cada GPU e NPU: motor mais ocupado e memória em uso; temperatura e clock) |
| `run benchmark memory [--size-mb N]` / `run benchmark disk --folder <pasta> [--size-mb N]` | os testes rápidos, sempre conferidos |
| `get capability [id...]` | a capacidade de IA declarada de cada chip (TOPS int8 e fp16, banda, memória para IA; rápido) |
| `run benchmark ai [id...] [--seconds N] [--file f.json]` | a capacidade medida de cada chip e o score do chip e da máquina (pesado: aquece todos os chips) |
| `get config` / `set backend-python <backend> <python>` / `set python-search <pasta...> [--add]` | onde mora o Python de cada backend |
| `get runs --log f.jsonl` / `get health --log f.jsonl` / `logs run <nome> --log f.jsonl [--follow]` | as execuções vigiadas |

Exemplos reais (`-o json`, cortados):
```
hw-ai-probe get devices -o json
[{"id": "gpu.0", "type": "gpu", "identified": true, "vendor": "NVIDIA", "name": "NVIDIA GeForce RTX 4060 Laptop GPU",
  "model": "pci:10de:28a0", "driver_version": "32.0.16.1060", "memory_mb": 8188, "shared_memory": false,
  "precisions": ["fp32", "fp16", "bf16", "int8", "fp8"],
  "backends": [{"name": "cuda", "index": 0}, {"name": "openvino", "device": "GPU.1"}, {"name": "vulkan", "index": 1}],
  "hint": null, "raw": {"dxgi_index": 1}}, ...]

hw-ai-probe get usage -o json
[{"device": "memory", "name": "system memory", "utilization_pct": 51.2, "memory_used_mb": 16478, "shared_memory_used_mb": null,
  "memory_mb": 32213, "temperature_c": null, "clock_mhz": null},
 {"device": "gpu.0", "name": "NVIDIA GeForce RTX 4060 Laptop GPU", "utilization_pct": 0.0, "memory_used_mb": 0,
  "shared_memory_used_mb": 0, "memory_mb": 7956, "temperature_c": 53, "clock_mhz": 2010}, ...]

hw-ai-probe run benchmark memory --size-mb 32 -o json
{"benchmark": "memory", "device": "memory", "result": {"copy_gb_s": 25.887, "read_write_gb_s": 51.774, "block_mb": 32,
 "repetition_count": 1543, "thread_count": 8}, "elapsed_s": 2.05, "checked": true,
 "check": "sha256 of destination equals sha256 of source (32 MB)"}
```

### Esquemas
- **Contrato:** todas as saídas para máquina (o `-o json`, os arquivos que a lib grava e os dicionários da API Python) estão em
  `hw_ai_probe/contract.json`: cada campo, o tipo e se pode ser `null` ou faltar. **Nomes:** a mesma informação tem o mesmo nome em
  todo comando; inglês `snake_case`; medida termina na unidade (`_mb`, `_mhz`, `_c`, `_pct`, `_s`, `_gb_s`…; `memory_mb` é sempre um
  tamanho de memória); contagem termina em `_count`; hora termina em `_at` (ISO 8601 UTC com `Z`); `device` aponta um dispositivo;
  `problem` diz o que deu errado e `hint` o que fazer.
- **Inventário** (`scan devices`): `{"schema": "hw-ai-probe/inventory/v3", "os": {"system", "release", "machine"}, "devices": [...],
  "memory": {"memory_mb", "modules": [{"memory_mb", "speed_mhz", "type"}]}, "disks": [{"model", "size_gb", "type", "bus"}],
  "audio": [{"name", "vendor"}], "warnings": [{"source", "problem", "hint"}]}`. **`warnings` vazio = retrato completo**; cada aviso diz
  qual fonte do sistema falhou ou voltou vazia (`cim`, `cim.gpu`, `dxgi`, `dxcore`, `backend <nome>`, `cpu`, `memory`) e o que fazer.
  O `get devices` escreve os mesmos avisos na saída de erro (`warning: …`), sem mudar o JSON.
- **Dispositivo:** `id` (`tipo.número`; entre as GPUs, `gpu.0` é a de mais memória dedicada), `type` (`cpu`, `gpu`, `npu`,
  `unknown`), `identified` (false: o sistema não disse o que é — leia `raw`), `vendor`, `name`, `model` (`pci:<fabricante>:<dispositivo>`
  no PCI), `driver_version`, `firmware_version`, `memory_mb` (null = desconhecida, não zero), `shared_memory` (true = integrada,
  usa a memória do sistema), `max_pcie_generation` e `max_pcie_lane_count` (o link PCIe máximo: 4 e 16 = PCIe 4.0 x16; `null` no chip
  que fica dentro do processador), `instructions`, `precisions`, `backends` (`[{name, index | device}]`; vazio = nenhum runtime de IA
  instalado), `hint` (o que instalar), `raw` (o que o sistema disse, sem mexer).
- **Benchmark:** `benchmark`, `device`, `result` (cada nome com a unidade), `elapsed_s`, `checked`, `check`; no disco também `folder` (a pasta do usuário
  aparece como `~`), `read_mode` (`unbuffered` ou `buffered`) e `note`.
- **Uso:** uma linha por dispositivo (`memory`, `cpu.0`, cada GPU e NPU): `device`, `name`, `utilization_pct`, `memory_used_mb`,
  `shared_memory_used_mb`, `memory_mb`, `temperature_c`, `clock_mhz`, `pcie_generation`, `pcie_lane_count` (o link PCIe
  agora: cai em repouso por economia; se fica baixo sob carga, a placa está num slot ou riser mais lento; decide quanto demora
  carregar um modelo e o quanto sofre o offload). `null` = o sistema não informa (não é zero). CPU no Windows: uso e clock pelos
  contadores de desempenho; a temperatura só vem se a máquina expõe zonas térmicas ACPI sem administrador, e é a zona mais quente
  (pode ser uma zona vizinha da CPU). CPU no Linux: `/proc/stat`, `cpufreq` e o sensor da CPU no `hwmon`. GPUs: temperatura e clock
  pelos plugins (hoje a NVIDIA). Fora do Windows, o inventário que dá os ids é levantado uma vez por processo.
  Sem os contadores (num sandbox, ou com o serviço desligado), o `get usage` avisa na saída de erro (`warning: pdh: …`) e o uso sai
  `null`; o JSON da saída não muda.
- **Execuções** (log JSONL da sentinela): eventos `start`, `process`, `heartbeat`, `end`, `error`, com `event_at`, `run`, `task`,
  `device`, `pid`, `pid_started_at`; estados `ok`, `error`, `running`, `stalled`, `lost` (com `problem`); a saúde conta
  `run_count`, `ok_count`, `error_count`, `running_count`, `stalled_count`, `lost_count`; erros classificados
  (`out_of_memory`, `timeout`, `device_lost`…).
- **Medidas** (`measurements.json`, esquema `hw-ai-probe/measurements/v2`): `updated_at` e, por tarefa e dispositivo, `value`,
  `unit` (a unidade varia por tarefa), `quality`, `checked`, `measured_at`, `source`.
- **Horas:** ISO 8601 em UTC com `Z`: `YYYY-mm-ddTHH:MMZ` nas medidas, com os segundos no log das execuções.

### O score de IA
- **Declarada** (`get capability`): o que o chip promete, denso (sem esparsidade). Fontes: o catálogo do runtime (OpenVINO
  `DEVICE_GOPS` para CPU/GPU/NPU Intel), a conta pelo driver (NVIDIA: SMs × clock × a taxa densa por SM da arquitetura, pela API
  do driver, sem dependência), ou a estimativa da CPU (núcleos físicos × clock base × operações por ciclo do melhor conjunto de
  instruções: VNNI, AVX2+FMA, AVX-512, AMX). A banda declarada: a da placa discreta (clock da memória × barramento) ou a da RAM
  (velocidade × 8 bytes por módulo listado) para CPU, GPU integrada e NPU.
- **Medida** (`run benchmark ai`): em **cada** runtime de IA do chip que sabe medir (hoje o PyTorch com CUDA para NVIDIA e o
  OpenVINO para CPU, GPU e NPU — uma NVIDIA é medida pelos dois), sem instalar nada além do runtime; o chip fica com o runtime **todo
  conferido** de maior score (o problema de um runtime que falhou fica em `check`). Computação: alguns formatos (matmul quadrada, matmul de prefill de LLM, convolução 3×3, e a atenção de um transformer — esta
  só em fp16) em fp16 e em int8, com os dados já no chip, e vale o **melhor formato que conferiu** (cada chip tem o seu: a Arc integrada rende ~4× mais em convolução int8 do que em
  matmul; a NPU, ~40% mais); a lista `tests` traz cada teste de cada runtime (formato, precisão, `throughput_tops` — a vazão, muitas requisições juntas —,
  `latency_ms` — uma requisição sozinha, a mediana de 10 —; a vazão de cada teste é a mediana de 3 janelas que somam o tempo do teste,
  para um pico ou uma queda passageira não decidir o número; a latência é o que sentem a voz em tempo real e o primeiro token de um LLM,
  `error_pct`, `checked`); à parte, fora do score, a geração de um LLM com pesos **int4** (matriz × vetor com os pesos comprimidos em 4 bits:
  `bandwidth_gb_s` dos pesos e `throughput_tops`; no OpenVINO; o PyTorch não tem int4 nativo sem bibliotecas extras; `runs_as` é `int4`
  quando o modelo compilado mostra os pesos em int4, como na CPU, e `null` quando o runtime não mostra, como na GPU e na NPU; se mostrar
  os pesos desempacotados, o teste não conta); banda: matriz × vetor (lê a matriz inteira a cada vez, como um LLM gerando texto); cada uma **conferida**
  contra a CPU (fp16 e banda: erro relativo; int8: exato no CUDA, erro de quantização no OpenVINO; no OpenVINO a conferência usa o
  máximo e a soma de cada linha, e o int8 que estoura na saída em fp16 é refeito com a saída em f32). O que não confere vira `null` e
  `checked: false`, com o erro em `check`. Também: `transfer_gb_s` (RAM → placa discreta), `compile_s`, `startup_s` (do início do
  processo ao primeiro resultado conferido), `release_s` e `memory_released` (a memória voltou?), e `fp16_runs_as` (a precisão que o
  runtime usou de fato nos testes fp16: a CPU sem fp16 nativo usa fp32). A RTX também é medida pelo OpenVINO, que nela roda por um
  caminho genérico (0,05–0,5 TOPS contra 24 pelo CUDA): o `tests` mostra o quanto o runtime pesa no mesmo chip.
- **Score do chip** = 1000 × ∛(computação/10 TOPS × banda/100 GB/s × memória/8 GB), com a computação = média geométrica do int8 e do
  fp16 conferidos (só um: ele). Memória para IA: a dedicada (placa discreta), a RAM (CPU), ou o maior entre o que o chip informa e
  metade da RAM (integrada, NPU). O eixo da memória é linear até 8 GB e, acima, soma 1 ponto a cada vez que dobra
  (8 GB = 1, 16 GB = 2, 32 GB = 3, 64 GB = 4, 128 GB = 5): mais memória sempre conta (cabe modelo maior), mas não domina — a CPU
  com 128 GB de RAM não passa uma placa muito mais rápida só pela quantidade.
  A referência (`reference` na saída) é fixa: mudá-la é uma nova versão do contrato.
- **Expectativa de tokens/s de um LLM** (`llm_3b_int4_tok_s` … `llm_70b_int4_tok_s`, por chip): para gerar cada token, um LLM lê
  todos os pesos uma vez, então o teto é **banda ÷ tamanho dos pesos em int4** (meio byte por parâmetro + 10% de escalas e
  embeddings: 7B ≈ 3,85 GB). Usa a melhor banda conferida do chip (matriz × vetor ou os pesos int4). É o teto para uma pessoa por
  vez, com o modelo inteiro na memória do chip; os programas (llama.cpp, Ollama, OpenVINO GenAI) chegam a uns 60–85% disso; a leitura
  do prompt (prefill, que depende dos TOPS) não entra; o modelo só "cabe" se sobrar 1 GB para o contexto, as ativações e o runtime;
  o que não cabe sai `null`. Por número de parâmetros, sem nome de modelo.
- **Score da máquina:** `best_score` e `best_device`, e `total_score` (a soma por domínio de memória); e os TOPS da máquina, a soma
  dos chips:
  `total_int8_tops` e `total_fp16_tops` (medidos), `declared_total_int8_tops` e `declared_total_fp16_tops` (declarados).
- Os números medidos ficam abaixo dos declarados (o declarado é o pico; o notebook limita a potência; a matmul de teste é uma só);
  compare chips pelo medido.

### Calibração contra o Geekbench AI (2026-12-12)
Os números não são comparáveis um a um (o Geekbench AI roda modelos reais e dá pontos; a lib mede o hardware em TOPS), mas a
**proporção entre os chips** deve bater — e bate. Fonte: as medianas públicas do [Geekbench Browser](https://browser.geekbench.com/search?k=ai&q=Core+Ultra+7+155H)
para o Core Ultra 7 155H pelo OpenVINO (CPU: 30 resultados; Arc: 35; NPU: 82), contra a medida da lib nesta máquina; a NPU vale 1,0:

| Chip | Geekbench AI quantizado | lib int8 | Geekbench AI meia precisão | lib fp16 |
|---|---|---|---|---|
| NPU | 13.394 → 1,00 | 4,75 TOPS → 1,00 | 8.670 → 1,00 | 2,83 TOPS → 1,00 |
| Arc integrada | 18.713 → 1,40 | 6,86 TOPS → 1,44 | 12.396 → 1,43 | 3,21 TOPS → 1,13 |
| CPU | 6.421 → 0,48 | 2,51 TOPS → 0,53 | 2.668 → 0,31 | 0,75 TOPS → 0,27 |

O int8 bate quase exato; no fp16, a lib vê a Arc um pouco abaixo (o Geekbench usa modelos que a Arc acelera melhor do que uma
matmul crua). A RTX 4060 Laptop não entra na conta: no Geekbench ela só aparece pelo ONNX DirectML (mediana ~28.900 meia
precisão, ~12.900 quantizado), um caminho mais fraco que o CUDA — o mesmo efeito que a lib mostra ao medir a RTX pelo OpenVINO.
Também aparece no Geekbench o peso do runtime na Arc: pelo DirectML, ~8.000 em meia precisão, contra ~12.400 pelo OpenVINO.

### Erros
- Código 0: deu certo. Código 2: erro esperado, com `{"error": "...", "hint": "o que fazer"}` em `-o json` (ex.: `describe device
  gpu.9` → `{"error": "unknown device: gpu.9", "hint": "list the ids with: hw-ai-probe get devices"}`). **Siga o `hint`.** Código 1:
  falha inesperada (o tipo da exceção vem na mensagem).
- `checked: false` num benchmark: a medida não bateu com a conferência; não use o número.
- Aviso no inventário (`warnings`, ou `warning:` na saída de erro): o retrato está incompleto — um ambiente restrito (sandbox) pode
  bloquear o WMI. Não conclua que um dispositivo não existe; siga o `hint`.

### Limites
- A lib não escolhe chip nem roda modelos de IA; quem decide é o programa que usa a lib.
- Fontes no Windows: a CPU pelo registro (nome, fabricante, modelo), com os núcleos pela API (e, numa CPU híbrida, quantos são de
  desempenho e quantos eficientes, pela classe de eficiência de cada um) e as instruções pelo `IsProcessorFeaturePresent`, pelo NumPy,
  se houver, e pela folha 7 do `cpuid` (AVX-VNNI, AVX-512, AMX; no Windows x64, por um trecho fixo de 24 bytes de código de máquina
  numa página executável, o mesmo método do py-cpuinfo; se o sistema não deixar, a lib segue sem); o driver dos
  aceleradores pelo registro; as GPUs pelo CIM com o DXGI e o DXCore; memória, discos e áudio pelo CIM. O inventário completo leva
  ~2 s nesta máquina de teste (o coletor e os plugins rodam ao mesmo tempo).
- Sem o PowerShell/CIM (num sandbox, por exemplo), as GPUs vêm do DXGI, a NPU do DXCore e o tamanho da memória da API direta; ficam
  vazios os discos, os módulos de memória e o áudio, e o aviso `cim` diz isso.
- Uso ao vivo de GPU e NPU: no Windows, todas pelos contadores do sistema; fora dele, cada GPU e NPU do inventário com o uso que os
  plugins leem (hoje a NVIDIA, pelo `nvidia-smi`); a que nenhum plugin lê aparece com os valores `null` (existe, o uso é desconhecido).
- Sem DXCore (Windows anterior a 2020), a GPU integrada é deduzida pela regra de menos de 512 MB dedicados com memória compartilhada.
- No Linux, os módulos de memória pedem root (ficam vazios); o firmware quase nunca vem do sistema.
- A saída nunca traz o nome do usuário nem o do computador; a pasta do usuário vira `~`.
- Um backend só aparece se a ferramenta ou o módulo dele estiver instalado (neste Python ou num ambiente configurado).
- Capacidade de IA: a medida só existe onde há um runtime que mede (PyTorch com CUDA, OpenVINO); GPUs de outros fabricantes ficam com a
  declarada e sem score até ganharem um plugin que mede. A estimativa da CPU conta
  os núcleos eficientes de uma CPU híbrida pela metade (metade da largura vetorial) e usa o clock base (o real, sob carga, varia).
- A banda é medida em vários tamanhos de matriz (64, 128, 256, 512 MB; só os que têm pelo menos o dobro do maior cache: o L3 do
  processador, lido do sistema, ou o L2 da placa NVIDIA) e vale o melhor que conferiu — cada tamanho aparece em `tests`. O piso do
  cache evita medir o cache no lugar da memória; os vários tamanhos evitam um caminho ruim do runtime (na Arc integrada: 64 MB →
  ~40 GB/s, 512 MB → ~7, a queda é do software, não da memória). O maior cache do processador também vai no inventário
  (`raw.cache_mb` da CPU).
- No Linux, a estimativa da CPU pede o clock base (`cpufreq/base_frequency`, do driver intel_pstate); sem ele, fica `null`. A banda
  declarada da RAM pede os módulos, que no Linux só o root lê: sem root, fica `null` (a medida não depende disso).
- O score de um chip usa só os números que conferiram; se um dos testes não rodou ou não conferiu, o chip sai com `checked: false`
  (o motivo em `check`) e o score dele vem do que sobrou — compare com cuidado.

### A skill
O [SKILL.md](https://github.com/assisjrs/hw-ai-probe/blob/main/SKILL.md) é o que um agente carrega para usar a lib: o quando usar, o fluxo e as regras. Ele se basta; esta parte é
o aprofundamento.
