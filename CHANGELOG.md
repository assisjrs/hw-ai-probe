# Changelog

Todas as mudanças relevantes da hw-ai-probe ficam aqui. O formato segue o [Keep a Changelog](https://keepachangelog.com/pt-BR/1.1.0/)
e as versões seguem o [Versionamento Semântico](https://semver.org/lang/pt-BR/). O porquê das decisões de arquitetura está nos
[ADRs](docs/adr/README.md).

## [Não lançado]

### Adicionado
- **`run benchmark ai --backend <runtime[,runtime]>`:** mede só com os runtimes pedidos. Com `run benchmark ai gpu.0 --backend cuda`,
  uma placa que também aparece no OpenVINO é medida só pelo PyTorch, e o outro runtime nem começa. Um chip sem nenhum dos runtimes
  pedidos fica fora do resultado. Um nome errado é erro, com a lista dos runtimes que medem.

### Corrigido
- **Tabela com texto de várias linhas:** um `problem` com quebras de linha (o fim da saída de um comando, em `get runs`,
  `get health` e `logs run`) quebrava a linha da tabela. Agora cada linha de dados é uma linha da tabela, com as quebras
  mostradas como ` / `.
- **PCIe de um chip sem link (Linux):** uma GPU integrada que o sysfs descreve com `Unknown` e largura `255` (HD Graphics 520)
  saía com `max_pcie_lane_count: 255`. Só vale uma largura real (1, 2, 4, 8, 12, 16 ou 32); o resto vira `null`, como a geração.
- **Dica de um chip cujo runtime não mede:** uma placa com `cuda:0` (pelo `nvidia-smi`) e sem PyTorch saía do `run benchmark ai`
  com uma dica genérica. Cada runtime que mede declara o que instalar, e a linha do chip passa a dizer, por exemplo, para
  instalar o PyTorch com CUDA e apontar `set backend-python cuda <python>`.
- **`set backend-python` confere o que recebe:** recusa um backend que não existe (antes, `xyz` era gravado e nunca usado) e um
  Python que não tem o módulo do backend (`openvino`, `torch`, `onnxruntime`), dizendo o que instalar. O `cuda` passa a ser
  aceito (o PyTorch dele também podia morar noutro ambiente).
- **Log inexistente:** `get runs`, `get health` e `logs run` com um `--log` que não existe davam "(nothing)" com código 0, e um
  erro de digitação passava por "nenhuma execução". Agora é erro (`log not found`). `logs run --follow` continua esperando o
  log ser criado. Quem consultava `get health` antes da primeira execução deve esperar o log existir.
- **`explain runs`:** os campos de `logs run` sobrescreviam os de `get runs`, e saíam `status: end event only` e `error_class:
  see explain runs`. Um campo mantém o significado do primeiro comando que o define, e o `error_class` dos eventos lista as classes.
- **Opção ignorada no benchmark:** `run benchmark memory --seconds 2` aceitava a opção e a ignorava. Cada benchmark recusa as
  opções que não usa e diz quais aceita.
- **TOPS declarados de placa NVIDIA antiga:** uma Maxwell (GeForce 930M, 5.0) saía sem TOPS. Sem unidades de fp16 e int8, o fp16
  conta a taxa de fp32 (como numa CPU sem fp16) e o int8 fica `null`. Os TOPS declarados pelo driver passam a ter duas casas
  decimais, como os da CPU e agora também os do OpenVINO: um chip pequeno (0,72 TOPS) não vira mais 0,7 nem 0,0.
- **`run benchmark ai` com OpenVINO não estoura mais a memória:** numa CPU com cache grande (504 MB de L3, matriz de 1024 MB),
  a medida passava de 13 GB de RAM e o sistema a matava, e a linha do chip dizia só "timeout or crash". O teste int4 e a matriz
  da banda deixaram de fazer cópias inteiras (1024 MB: de mais de 13,6 GB para 9,4 GB), e só entram os tamanhos cuja medida
  cabe na RAM livre; se nenhum couber, a medida não começa e o chip traz `problem` e `hint` dizendo quanto falta
  ([ADR-0014](docs/adr/0014-medida-cabe-na-ram-livre.md)).
- **CPU de servidor em máquina virtual (Linux):** sem `cpufreq` (comum em VM), o `base_clock_mhz` saía `null` e, com ele,
  o TOPS declarado da CPU. Agora vem do `cpufreq`, senão do `@ N GHz` do nome, senão (só dentro de um hipervisor) do `cpu MHz`
  fixo do `/proc/cpuinfo`; numa máquina física esse último continua fora, porque é o clock do momento.
- **`precisions` com `fp16`:** uma CPU com `avx512_fp16` calcula fp16 nativamente e passa a listar `fp16`.

## [0.3.1] - 2026-12-13

### Adicionado
- **Plugin do Claude Code:** o repositório é um marketplace (`.claude-plugin/marketplace.json`); `/plugin marketplace add
  assisjrs/hw-ai-probe` e `/plugin install hw-ai-probe@hw-ai-probe` instalam a skill. Ela passa a morar em
  `plugins/hw-ai-probe/skills/hw-ai-probe/SKILL.md`, onde o `gh skill install` e o `npx skills add` também a acham.
- **README na página do PyPI:** selos do PyPI e do CI e a instalação como plugin do Claude Code (o pacote não muda).

## [0.3.0] - 2026-12-13

### Adicionado
- **`get skill [--file <caminho>]`:** a skill para agentes vai no pacote; o comando mostra o texto (em `-o json`: `name`,
  `description`, `content`) ou grava onde você mandar, sem rede. No repositório, a skill fica em `skills/hw-ai-probe/SKILL.md`,
  o padrão Agent Skills, para `gh skill install` e `npx skills add` copiarem só ela.
- **`Console.command(..., text=)`:** um comando que devolve um documento declara o campo de texto, que a tabela imprime como está.

### Mudado
- **API Python em inglês:** todo o código passa a inglês — pacotes, módulos, funções, classes, constantes, parâmetros,
  comentários e docstrings. Os principais: `hw_ai_probe.inventory` (`collect()` no lugar de `levantar()`), `commands`,
  `contract` (`validate()`), `power`, `ai` (`measure()`), `measurements` (`now()`, `from_local()`, `load()`, `write()`,
  `register()`), `processes` (`parents_of()`), `sentinel` (`Run`, `watch_process()`, `events()`, `health()`), `usage`,
  `gpu_usage` (`read_now()`, `read_devices()`), `console` (`Console.command()`, `Console.run()`, `Error`). O parâmetro
  `inventario=` de `usage.read` passa a `inventory=`. O arquivo do contrato passa a `contract.json`, e as saídas
  `python: uso_gpu.*` do contrato, a `python: gpu_usage.read_now()` e `read_devices()`.

### Corrigido
- **Saída redirecionada no Windows:** com a saída num arquivo ou em outro programa, o Python escrevia em cp1252: o JSON saía
  com bytes que não são UTF-8 e o `explain` travava no caractere `→`. O JSON sai em ASCII (acentos como `\u00e9`) e o texto
  redirecionado, em UTF-8.
- **CPU sem o NumPy:** FMA, F16C e BMI2 vêm do `cpuid` (folhas 1 e 7); sem o NumPy faltavam, e o fp16 declarado da CPU caía
  pela metade (ADR-0009).
- **Classe de erro `timeout` por engano:** uma saída com "passed" seguido de número ("checks passed 10/12") era
  classificada como `timeout`.
- **`explain` incompleto:** `explain runs` não explicava `pid`, `pid_started_at` e `heartbeat_max_s` dos eventos; `explain health`,
  os campos das execuções dentro de `problems`; `explain benchmark`, os campos de `result` (memória e disco), da referência e
  da máquina (`best_score`, `total_score` e os totais de TOPS).
- **Avisos de terceiros:** faltava o backend `metal` (o `system_profiler` do macOS).

## [0.2.0] - 2026-12-13

Esta versão aprofunda a capacidade de IA: novos formatos de teste, medidas mais estáveis, a expectativa de tokens por segundo de
um LLM e um retrato mais fiel da CPU. A fórmula do score mudou: os scores de chips com mais de 8 GB não se comparam com os da
0.1.0.

### Adicionado
- **Atenção de transformer no benchmark de IA:** mede a atenção (32 cabeças, 512 tokens) em fp16, a peça central dos LLMs.
- **Geração de LLM com pesos int4:** mede quantos GB/s de pesos comprimidos cada chip lê, fora do score; só conta quando o
  modelo compilado mostra os pesos em int4 (ADR-0010).
- **fp16 com acumulação em fp16 pela CUDA:** a matmul em fp16 é medida também acumulando em fp16, o modo que o declarado das
  placas de consumo supõe; aparece nos testes, fora do número do chip, que é o da acumulação em fp32 (ADR-0006).
- **Opções da linha de comando:** `--version`, `--help` depois de qualquer comando, `--opcao=valor`, e uma opção desconhecida
  passa a ser erro (código 2) com a lista das aceitas.
- **Autocompletar** para os dois nomes, `hw-ai-probe` e `hw`; `__version__` no pacote.
- **Autoria:** nome no LICENSE e em `authors`/`maintainers` do `pyproject.toml` (sem e-mail), como nos projetos abertos.
- **Publicação pela Release do GitHub:** a versão do pacote vem da etiqueta da release; pré-lançamento vai para o TestPyPI
  (desligada até o repositório ser público).
- **Fonte de energia na medida de IA:** `power_source` diz se a máquina estava na tomada ou na bateria; na bateria, o comando
  avisa que os números podem sair 30–60% menores.
- **Teto de tokens por segundo:** `llm_3b_int4_tok_s` a `llm_70b_int4_tok_s` por chip, pela banda medida; `null` quando o
  modelo não cabe na memória do chip (com 1 GB de folga para o contexto, as ativações e o runtime).
- **TOPS somados da máquina:** `total_int8_tops`, `total_fp16_tops` e os declarados.
- **CPU híbrida:** núcleos de desempenho e eficientes no inventário; o maior cache do processador (`cache_mb`).
- **Instruções da CPU pelo `cpuid`:** o AVX-VNNI aparece no Windows; AVX-512 e AMX só contam se o sistema os habilitou, o
  que a lib lê pela API do Windows (ADR-0009).
- **Aviso no `get usage`:** quando os contadores do Windows não respondem, a saída de erro diz por quê.
- **Suporte oficial escrito:** Windows x64 primeiro, Linux depois, Python 3.10 ou mais novo (ADR-0011).

### Mudado
- **Nome:** a lib se chamava elo-hardware e passa a ser **hw-ai-probe**: o pacote, o import (`hw_ai_probe`), os comandos
  (`hw-ai-probe` e o apelido `hw`), a pasta de configuração (`~/.hw-ai-probe`), as variáveis (`HW_AI_PROBE_*`) e os esquemas
  (`hw-ai-probe/inventory/v3`, `hw-ai-probe/measurements/v2`).
- **Score de IA:** a memória soma um ponto a cada vez que dobra acima de 8 GB, no lugar do teto de 32 GB (ADR-0008). Todos os
  scores de chips com mais de 8 GB mudam.
- **Soma da máquina por domínio de memória:** CPU, GPU integrada e NPU dividem a RAM, então da soma entra o melhor deles,
  mais cada placa dedicada (ADR-0008).
- **Banda de memória:** medida em vários tamanhos acima do dobro do cache; vale o melhor (ADR-0007).
- **Vazão de cada teste:** a mediana de três janelas no mesmo tempo total (ADR-0006).
- **Página do `cpuid`:** nasce gravável e vira só leitura e execução antes de rodar (W^X), o que evita alarme de antivírus e
  de políticas corporativas.

### Corrigido
- **Fonte de energia no Linux:** reconhece também as fontes USB_DCP, USB_CDP, USB_ACA e USB_PD_PPS, ignora entradas de periféricos
  (`scope` igual a `Device`: mouse, base, controle) e, numa máquina sem bateria própria (um desktop), diz `ac` em vez de `battery`.
- **Árvore de processos sem `/proc`** (macOS): devolve vazio em vez de falhar.
- **`logs run`** de uma execução que terminou bem violava o contrato (o campo `status` do evento de fim).
- **PyTorch no mesmo ambiente da lib** não era achado, e a busca nos ambientes esquecia o `torch` quando o OpenVINO era
  procurado antes: a CUDA ficava sem medida.
- **Inventário coletado duas vezes** no `get capability` e no `run benchmark ai <id>`.
- **Atenção na NPU:** era reprovada por uma soma da conferência que dava infinito; a conferência soma um eixo por vez e a atenção
  passa a contar (ADR-0006).
- **int8 pela CUDA:** a matriz B ia em ordem de linha e a medida caía num caminho lento da biblioteca de matrizes; com o
  layout certo, uma RTX de notebook passa de ~22 para ~80 TOPS (ADR-0006).
- **Cache do processador:** a estrutura do Windows era lida com o alinhamento errado e dava 4 MB no lugar de 24.
- **Medida pela CUDA:** o resultado se perdia no fim da medida.
- **Banda da placa pela CUDA:** os tamanhos não dependem mais do cache da CPU.
- **Liberação de memória:** os testes de banda e de int4 liberam o modelo também quando falham no meio.
- **Núcleos de baixo consumo no Linux:** passam a contar como eficientes.

## [0.1.0] - 2026-12-12

Primeira versão: inventário, uso ao vivo, benchmarks conferidos e capacidade de IA, com console em inglês e saída em JSON
validada por contrato.

### Adicionado
- **Inventário agnóstico de marca:** CPU, memória, discos, GPUs e NPUs como `tipo.número`, com os runtimes de IA que podem usar
  cada dispositivo e o que instalar quando nenhum pode (ADR-0004); no Windows pelo CIM, pelo registro, pelo DXGI e pelo DXCore,
  no Linux por `/proc` e `/sys`; avisos quando uma fonte falha.
- **Uso ao vivo (`get usage`):** memória, CPU, cada GPU e NPU, temperatura, clock e o link PCIe atual.
- **Benchmarks de memória e disco** só com a biblioteca padrão, conferidos por sha256.
- **Capacidade de IA (`get capability`, `run benchmark ai`):** TOPS declarados e medidos em int8 e fp16 por todos os runtimes
  de cada chip, banda de memória, latência e o score do chip e da máquina (ADR-0006).
- **Sentinela de execuções:** início, sinais de vida, fim e erro em JSONL; execuções travadas e perdidas.
- **Plugins de runtime** (CUDA, OpenVINO, DirectML, Vulkan, ROCm, Metal) em processo isolado (ADR-0002).
- **Contrato das saídas** com nomes e unidades iguais em todos os comandos (ADR-0005).
- **Console `<verbo> <recurso>`** com `api-resources`, `explain`, `completion` e saída em tabela ou JSON.

