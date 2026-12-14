# Changelog

Todas as mudanças relevantes da hw-ai-probe ficam aqui. O formato segue o [Keep a Changelog](https://keepachangelog.com/pt-BR/1.1.0/)
e as versões seguem o [Versionamento Semântico](https://semver.org/lang/pt-BR/). O porquê das decisões de arquitetura está nos
[ADRs](docs/adr/README.md).

## [Não lançado]

### Adicionado
- **`run benchmark ai` mede a banda das GPUs pelo Vulkan (ADR-0024):** o backend `vulkan`, que só aparecia no inventário, passa a
  medir a banda de memória de cada GPU com um compute shader de matriz × vetor, conferido contra o NumPy, no Python que tem o `wgpu`
  (`pip install wgpu numpy`). Roda em GPUs de qualquer fabricante, no Windows e no Linux, e dá os tetos de tokens/s de LLM. Não mede
  TOPS (um shader portátil não usa as unidades de matriz da GPU): com ele, int8 e fp16 ficam `null`, o chip fica sem score e o
  `checked` vale para o que ele mediu. Quando o chip também tem um runtime que mede computação, esse continua sendo o escolhido.
- **Condições da medida (contrato versão 2, ADR-0018):** o `run benchmark ai` passa a trazer o perfil de energia (`power_profile`:
  no Windows o plano ativo, no Linux o perfil do firmware, a preferência de energia da CPU ou o governor; `power_profile_source` diz
  de onde veio) e, por chip, a maior temperatura enquanto ele era medido (`peak_temperature_c` do próprio chip e
  `peak_cpu_temperature_c` da CPU). A sentinela aceita `sensors` (por exemplo `usage.temperatures`): grava as temperaturas nos eventos
  e `get runs`/`get health` mostram o pico de cada dispositivo (`peak_temperatures`). `usage.temperatures()` lê só os sensores (27 ms,
  contra 229 ms da leitura inteira do uso) e não acorda uma placa em suspensão. No Windows, o "modo de energia" do Windows 11 ainda não
  é lido, e a temperatura da CPU é a zona térmica ACPI mais quente.
- **`run benchmark ai --backend <runtime[,runtime]>`:** mede só com os runtimes pedidos. Com `run benchmark ai gpu.0 --backend cuda`,
  uma placa que também aparece no OpenVINO é medida só pelo PyTorch, e o outro runtime nem começa. Um chip sem nenhum dos runtimes
  pedidos fica fora do resultado. Um nome errado é erro, com a lista dos runtimes que medem.
- **`run benchmark ai` mede GPUs pelo DirectML:** o backend `directml`, que só aparecia no inventário, passa a medir cada GPU
  (adaptador DXGI) com ONNX Runtime + DirectML, no Python que o tem (`pip install onnxruntime-directml numpy onnx`). Alcança GPUs
  que o PyTorch e o OpenVINO atuais não suportam, como a HD Graphics 4400 (Haswell) e a GeForce GT 740M (Kepler). Cada teste roda
  só na GPU (o que ela não executa sozinha falha, em vez de ir para a CPU) e sem cálculo antecipado. Uma GPU sem fp16 mede o fp16
  em fp32 (`fp16_runs_as: fp32`), um int8 que não confere com o NumPy não conta, e `int8_runs_as` fica `null` (o DirectML não
  informa). A banda usa matrizes acima do cache das GPUs (ADR-0015).

### Mudado
- **Tokens/s de LLM numa faixa de três tamanhos por chip (contrato versão 2, ADR-0021):** os tamanhos eram os mesmos cinco em todo
  chip (3B a 70B), e uma placa de 2 GB saía toda `null`. A escada vai de 0,5B a 671B (0,5, 1, 1,5, 3, 7, 14, 32, 70, 120, 235, 405
  e 671), e cada chip traz os três maiores que cabem na sua memória (ou os três menores, `null` os que não cabem). Os campos fora da
  faixa não aparecem, e `0.5` vira `0_5` no nome (`llm_0_5b_int4_tok_s`). A tabela do `run benchmark ai` troca a coluna fixa de 7B
  por uma coluna para cada tamanho que algum chip tem, em ordem de tamanho.
- **`run benchmark disk --folder` cria a pasta que falta:** uma pasta que ainda não existe (com as pastas acima dela) é criada e
  fica no disco, como já fazia o `--file`; antes o comando parava com `folder not found`. Só o arquivo temporário do teste é
  apagado. Um caminho que não pode virar pasta (abaixo de um arquivo, sem permissão) dá `could not create the folder` com a dica;
  um arquivo passado como pasta dá `not a folder`.
- **Windows e Linux com o mesmo suporte (ADR-0019, substitui o ADR-0011):** nenhum dos dois é mais o sistema principal.

### Corrigido
- **GPU só com Vulkan sem dica no `get devices`:** o Vulkan lista a GPU e mede só a banda (ADR-0024), e o inventário não dizia
  nada a uma Arc que só o tinha. Agora o `hint` diz o que lhe daria TOPS e score (DirectML ou OpenVINO numa GPU Intel; CUDA ou
  DirectML numa NVIDIA), pela mesma regra do `run benchmark ai`, que passa a morar no registro dos plugins; os `backends` não mudam.
- **Dica do `run benchmark ai` para GPU listando apenas runtime só-banda (`vulkan`):** quando não há `--backend`, a dica agora sugere também os runtimes de computação compatíveis com o chip (para TOPS e score), além do `wgpu` para banda. Uma GPU medida só pelo Vulkan (banda, sem score) também traz no `hint` o que lhe daria TOPS e score: o runtime de computação que ela lista e não pôde medir, ou os que podem medi-la.
- **`--output=<formato>` e `logs run --follow` em ASCII:** a forma `--output=json` passa a ser aceita como `--output json` (inclusive em erros de sintaxe/comando), como `--opção=valor` já valia para as outras opções (agora documentado no estilo dos comandos), e `logs run --follow` passa a imprimir JSON em ASCII como o restante da CLI.
- **Inventário no Windows sem WMI/CIM (sandbox) e NPU via DXCore:** quando todas as consultas `Get-CimInstance` voltam vazias (mesmo com o registro `gpu_mem` respondendo), o aviso passa a ser `cim` em vez de apenas `cim.disks`; no fallback pelo DXGI, as GPUs mantêm a memória lida do registro e o link PCIe único casado pelo modelo PCI. O DXCore passa a ler o modelo PCI (`HardwareID`) e a memória dedicada/compartilhada (marcando `shared_memory: true` na NPU), e os plugins (`openvino`, `cuda`, `rocm`) reconhecem o fabricante pelo modelo PCI ou pelo nome quando `vendor` está ausente, mantendo a dica do OpenVINO na NPU.
- **GPU integrada no Linux sem runtime (ADR-0022):** o coletor do Linux não marcava `shared_memory`. Sem OpenVINO ou Vulkan, uma
  HD Graphics 520 saía como GPU dedicada, sem a banda da RAM no `get capability`. Uma GPU direto no barramento raiz PCI, sem ponte
  acima e sem memória própria informada pelo driver, passa a sair como integrada, como no Windows. Numa máquina virtual a regra não
  vale, porque as nuvens põem a placa dedicada direto no barramento virtual.
- **`shared_memory` da CPU mudava com o OpenVINO instalado:** o OpenVINO chama a CPU de `INTEGRATED`, e `cpu.0` passava de `false`
  para `true`. Um runtime não muda mais o `shared_memory` da CPU, e o `explain devices` diz que o campo é das GPUs e NPUs.
- **fp16 de placa NVIDIA sem fp16 nativo:** numa placa de compute capability abaixo de 5.3 (Kepler e Maxwell, como a GeForce 930M),
  o CUDA dizia `fp16_runs_as: fp16`, e cada teste dizia `runs_as: fp16`, embora a placa não tenha aritmética fp16 e o número medido
  seja o de fp32 (o inventário já dizia `precisions: fp32`). Agora sai `fp32`, como no DirectML e no OpenVINO.
- **Teste do CUDA que não rodou:** um int8 recusado pelo cuBLAS (`CUBLAS_STATUS_NOT_SUPPORTED`) ficava com `runs_as: int8` na tabela
  de testes, sem resultado; agora fica `null`.
- **Nota duplicada do int8 emulado no OpenVINO:** o int8 é compilado duas vezes (o padrão do runtime e com saída em fp32), e numa GPU
  sem int8 o `check` listava o teste duas vezes. Agora é uma nota por teste: `emulated in fp16, then fp32 (not counted)`.
- **O OpenVINO tentava mandar telemetria quando a lib o sondava ou media:** `import openvino` manda um evento de uso a um
  servidor de análise. Todo Python de runtime que a lib executa agora roda com `OPENVINO_TELEMETRY_OPTOUT=1`, e o script do
  DirectML chama `disable_telemetry_events()` do ONNX Runtime; um valor que o ambiente já defina é mantido (ADR-0023).
- **A dica do CUDA para uma placa antiga sugeria um PyTorch que não roda nela:** as builds atuais do PyTorch começam na
  capacidade de computação 5.0, e uma GeForce GT 740M (`sm_35`) recebia a sugestão do `cu126`. Abaixo de 5.0, a dica diz que
  nenhuma build do PyTorch mede a placa com CUDA e aponta os outros runtimes que ela tem (por exemplo `--backend directml`). Um plugin pode dar a
  dica de medida por dispositivo (`measure_hint`).
- **Uma placa NVIDIA de notebook perdia os TOPS e a banda declarados no `get capability`:** com o driver 425.31, a GeForce GT 740M
  desliga alguns segundos depois do `cuInit`, e os atributos de clock passam a falhar (`CUDA_ERROR_UNKNOWN`). O inventário os lia
  a tempo, e o `get capability`, lendo de novo depois, ficava sem eles. Os atributos do driver agora são lidos uma vez por
  processo.
- **A dica de um chip sem runtime oferecia runtimes que não rodam nele:** a GPU integrada Intel Arc, sem nenhum runtime instalado,
  recebia no `run benchmark ai` a dica de instalar "cuda or directml or openvino", e o CUDA só roda em placas NVIDIA. Cada plugin
  que mede passa a dizer que chips aceita (`can_measure`), e a dica cita só os runtimes que podem medir aquele chip: na Arc, DirectML
  ou OpenVINO; numa placa NVIDIA, CUDA ou DirectML; numa CPU x86 de qualquer fabricante, OpenVINO.
- **`runs_as` com `f16` nas linhas de banda da NPU:** quando o OpenVINO não informa a precisão da execução (a NPU), o `runs_as`
  vinha do nome cru do tipo no OpenVINO (`f16`), enquanto todas as outras linhas dizem `fp16` ou `fp32`. Agora sai `fp16`.
- **DirectML media a GPU errada num notebook com duas GPUs:** a ordem dos adaptadores no DXGI muda de um processo para outro (a
  preferência de GPU de cada programa a altera). O inventário, no processo do `hw`, via a GeForce GT 740M como adaptador 0, e o
  Python da medida via a HD Graphics 4400 como 0: cada GPU saía com os números da outra. O plugin passa ao script o LUID do
  adaptador, que é o mesmo em todo processo, e o script mede o adaptador com esse LUID na ordem do seu próprio processo.
- **Placa NVIDIA de driver antigo sem `instructions`:** o `nvidia-smi` do driver 369.09 (GeForce GT 740M) não tem o campo
  `compute_cap`, e a placa saía sem `sm_xx`, embora o TOPS declarado do mesmo plugin já lesse a 3.5 pela API do driver. Sem o campo,
  a capacidade vem da API do driver (pela ordem PCI, a mesma do `nvidia-smi`), e as `precisions` seguem dela.
- **Tempo das execuções com `sensors`:** ler as temperaturas leva segundos no Windows (3,6 s num notebook de 2013), e esse tempo
  entrava no `elapsed_s`: uma execução de 0,9 s saía com 5,7 s, e o primeiro `heartbeat` com 3,9 s. O relógio começa depois da
  leitura do início, e cada evento marca o tempo antes de ler os sensores.
- **`problem` de um comando que saiu com erro:** `watch_process` de um comando que imprimiu `working` e saiu com código 3 mostrava só
  `working` no `get runs`/`get health`, e um comando que não imprimiu nada não mostrava problema. A mensagem começa com
  `exit code N` e segue com o fim da saída.
- **Chip lento não trava mais a medida (ADR-0020):** a GeForce 930M pelo OpenVINO leva 40 s por inferência, e a medida passava de uma
  hora até o plugin matá-la sem resposta. Um teste cuja execução de conferência já passa do tempo do teste é medido por ela, e o
  script tem um prazo: o que não couber fica de fora com nota, e a resposta vem com o que foi medido.
- **TOPS de um teste muito lento não aparecem mais como 0.0:** abaixo de 0,1, o valor guarda dois algarismos significativos (a matmul
  4096 da 930M pelo OpenVINO dá 0.0034 TOPS, e saía 0.0 conferido).
- **`--backend` que não mede o chip pedido:** `run benchmark ai cpu.0 --backend cuda` saía com código 0 e sem o chip; agora é um erro
  antes de medir, com os runtimes que medem o chip.
- **`--file` sem permissão:** o caminho é testado antes do trabalho; o benchmark não mede mais por minutos para falhar ao gravar.
- **TOPS do CUDA em uma casa decimal:** o script do CUDA arredondava os TOPS em uma casa e o do OpenVINO em duas; um teste de
  atenção de 0,03 TOPS saía como 0.0 TOPS, conferido. Os dois arredondam com a mesma constante (duas casas), e um teste de guarda
  confere que ela é igual em todos os scripts de medida.
- **Dica de runtime com `--backend`:** sem runtime que medisse o chip, `run benchmark ai gpu.0 --backend cuda` mandava também instalar
  e configurar o OpenVINO, que já estava configurado e tinha ficado de fora pela opção. A dica cita só os runtimes pedidos.
- **Chip sem int8 nativo saía reprovado sem motivo:** uma GPU com int8 emulado ou indisponível saía `checked: false` com `problem:
  null`, e a máquina inteira também, embora cada número mostrado tivesse conferido. A precisão que o chip não roda nativamente fica
  de fora, o `check` diz qual e com que runtime, e a linha continua conferida; um int8 que rodou e errou continua reprovando
  (ADR-0017).
- **Revisão dos benchmarks de memória e disco:** o bloco padrão do `memory` passa a ter teto de 1024 MB (numa CPU de cache enorme ia a
  4 GB, alocado duas vezes); a nota de bloco pequeno não pede mais um tamanho que a RAM livre recusaria, e com quase nenhuma RAM
  livre a medida não começa (antes copiava um bloco de 0 MB e dizia 0 GB/s conferido). No `disk`, uma montagem sobre outra no mesmo
  ponto passa a valer a de cima, e os escapes octais do `/proc/mounts` são lidos. `--file=` vazio deixa de ser ignorado. A decisão
  do tamanho do bloco fica no ADR-0016.
- **Ajuda do `run benchmark`:** citava o `--size-mb` só para o `disk`, embora o `memory` também o aceite. A ajuda lista as opções
  de cada benchmark, e um teste a confere contra a tabela de opções aceitas.
- **Caminhos com `~` e relativos:** a ferramenta mostra a pasta pessoal como `~`, mas `--folder '~/x'` dava `folder not found` (só o
  shell expande o `~`, e não entre aspas); uma pasta relativa saía como `.`; e `set backend-python` e `set python-search` gravavam
  um caminho relativo que só funcionava a partir daquela pasta. `--folder`, `--file`, `--log` e os dois `set` passam a aceitar `~` e
  a usar e gravar o caminho absoluto.
- **`explain benchmark`:** `device`, `checked` e `check` saíam com o texto do benchmark de IA (`device`: "the generic id (cpu.0,
  gpu.0, npu.0)"), errado para o `memory` e o `disk`, cujo device é `memory` ou `disk`. Os campos comuns descrevem todos os
  benchmarks, e o `note` diz sobre o que avisa.
- **Device no `run benchmark memory` e `disk`:** `run benchmark memory gpu.0` media a RAM e descartava o `gpu.0` sem aviso. Só o
  benchmark de IA mede chips; nos outros, um device é erro que aponta o `run benchmark ai <device>`.
- **`--size-mb` e `--seconds` com valor errado:** `--size-mb -5` dizia `invalid --size-mb: True`, porque o `-5` era lido como outra
  opção (e descartado), e a opção sem valor dizia o mesmo `True`. Um número negativo passa a ser lido como valor, e a mensagem mostra
  o que foi digitado ou diz que o valor falta.
- **Bloco do `run benchmark memory` conforme o cache da máquina:** um bloco que, com a cópia, ainda cabe perto do cache da CPU mede
  o cache e o custo de cada cópia, não a RAM (com L3 de 4 MB, 8 MB deram 7,4 GB/s contra 9–10 GB/s a partir de 32 MB), e saía sem
  aviso. O limite passa a ser 8× o maior cache da CPU de quem roda (64 MB se não for conhecido): abaixo dele o resultado traz uma
  nota, e o bloco padrão cresce até ele (dentro da memória livre) numa CPU de cache grande.
- **`run benchmark disk` numa pasta em memória:** com a pasta num tmpfs (o `/tmp` de muitos Linux), a leitura dava 2,8 GB/s e a
  nota dizia que o número refletia o disco. Uma pasta num sistema de arquivos em memória (tmpfs, ramfs) passa a ter uma nota
  dizendo que mediu a RAM, não um disco.
- **`run benchmark disk` numa pasta sem permissão:** `--folder /` ou `--folder /proc` terminava com o `PermissionError` cru do
  Python e código 1, porque a criação do arquivo de teste ficava fora do tratamento de erro. Agora é o erro de pasta de sempre
  (código 2), com a pasta na mensagem; um arquivo passado como pasta diz `not a folder`.
- **Escrita do `run benchmark disk` subestimada:** o sha256 dos dados era calculado dentro do tempo da escrita, e numa CPU lenta
  (360 MB/s de sha256) a escrita de um SSD SATA saía 188 MB/s em vez de ~395 MB/s. O hash passa a ser calculado fora do tempo
  medido, como já era na leitura.
- **`run benchmark memory` com bloco maior que a memória livre:** o bloco é alocado duas vezes (origem e destino), e no Linux um
  `--size-mb` maior que a RAM livre não era recusado (o sistema empresta memória que não tem) e levava a máquina ao swap. Agora o
  tamanho é conferido contra a memória livre antes de alocar, e o erro diz quanto cabe.
- **Mensagens de erro mais claras:** uma falha ao gravar o `--file` dizia "could not write the file: No such file or directory" sem
  dizer qual arquivo; agora diz o caminho (a pasta pessoal como `~`). Uma opção desconhecida num comando sem opções próprias dava
  "accepts: none", como se nem `-o` valesse; agora a dica diz as opções do comando e lembra `-o` e `--no-headers`. Os arquivos do
  `--file` passam a sair com fim de linha LF também no Windows (antes, CRLF), como o arquivo de medições.
- **Clock da GPU sem plugin de uso (Linux):** uma GPU integrada sem plugin que leia o uso (HD Graphics 520) saía toda `-` no
  `get usage`, embora o kernel mostre o clock dela a qualquer usuário. Quando nenhum plugin informa o clock, ele vem do sysfs do
  dispositivo PCI (o `act_freq` da placa ou do GT, que dá 0 com a GPU dormindo, ou o nível de DPM marcado com `*`). Uma GPU em
  suspensão (runtime suspend) não é lida, para não acordá-la.
- **`explain devices` sem o resto do `scan devices`:** descrevia cada device, mas não `schema`, `os`, `memory` (e os módulos), `disks`,
  `audio`, os campos de `warnings` nem a resposta do `scan devices --file`. Agora descreve todos, e o teste que confere o explain
  contra o contrato passa a cobrir o inventário inteiro.
- **Comando depois de `--` ignorado:** a linha de uso anunciava `[-- command...]`, mas nenhum comando roda um, e `get devices -- ls`
  listava os devices e descartava o `ls` sem aviso. Agora só um comando que roda outro aceita o `--`; os demais dão erro, e a linha
  de uso só mostra `[-- command...]` quando algum comando o aceita.
- **Tab depois do recurso:** o completar só conhecia o verbo e o recurso; `run benchmark <Tab>` oferecia `benchmark` de novo, e
  `explain <Tab>` e `completion <Tab>` não ofereciam nada. Agora o Tab completa os nomes fixos do comando (`ai`, `disk`,
  `memory`, só como primeiro nome), as opções depois de um `-`, os formatos depois de `-o`, os recursos do `explain` e os shells do
  `completion`, no bash e no PowerShell. Depois de uma opção que pede valor (`--file`, `--folder`, `--log`), o bash completa arquivos.
- **`get usage` de um device que não existe:** `get usage gpu.9` respondia "(nothing)" com código 0, enquanto `get device gpu.9`
  e `get capability gpu.9` dizem `unknown device`. Agora dá o mesmo erro, conferido contra o inventário: um device que existe mas
  ficou sem leitura (a fonte de uso falhou) sai sem linha e com um aviso no stderr, não como desconhecido.
- **`get runs` com um nome que não está no log:** respondia "(nothing)" com código 0, como se a execução ainda não tivesse
  começado, enquanto o `logs run` já dizia `unknown run`. Agora os dois dão o mesmo erro. Quem consultava `get runs <nome>` antes
  do primeiro evento da execução passa a receber código 2; para esperar o início, use `logs run <nome> --follow`.
- **`logs run --follow` de uma execução perdida:** um processo que morre sem evento de fim nunca grava esse evento, e o
  `--follow` esperava para sempre. Quando a execução fica `lost` (como o `get runs` já mostra), ele imprime o que há e termina
  com erro (`run lost: process <pid> is gone without an end event`, código 2). Uma execução só fica `lost` quando nem o vigia
  (o processo que gravou o início) nem o filho estão vivos: um filho que saiu enquanto um neto ainda escreve não conta mais como
  perdido. O `--follow` lê só os eventos da execução que segue.
- **`nvidia-smi` dos drivers antigos (Windows):** drivers anteriores aos DCH (369.09, GeForce GT 740M) instalam o `nvidia-smi` em
  `Program Files\NVIDIA Corporation\NVSMI`, fora do PATH e do System32. A placa ficava sem o backend `cuda`, sem banda declarada,
  sem temperatura no `get usage` e com a dica de instalar o driver que já tinha. O inventário e o uso ao vivo procuram também ali.
- **GPU NVIDIA Kepler (3.x) sem TOPS declarado:** a arquitetura faltava na tabela por SM. Como a Maxwell, não tem aritmética fp16
  nem produto int8: o fp16 conta a taxa fp32 (192 núcleos × 2 por SM) e o int8 fica `null` (a GeForce GT 740M sai com 0,79 TOPS fp16).
- **Dica de um chip que o runtime instalado não lista:** com o OpenVINO instalado (ele mede a CPU), a HD Graphics 4400, que ele
  não lista, continuava com a dica de instalar o OpenVINO. Quando o runtime da dica já respondeu por outro chip da máquina, a dica
  diz que ele está instalado mas não lista este (pode não suportar essa geração).
- **`declared_source` cobre todos os números declarados:** uma GPU integrada ou NPU sem runtime recebia a banda da RAM do sistema e
  saía com `declared_source: null`; com o catálogo de um runtime, a origem falava só dos TOPS. Quando a banda vem da RAM, a origem
  diz isso (`memory bandwidth: the system RAM …`), também na CPU.
- **PCIe de um chip sem link (Linux):** uma GPU integrada que o sysfs descreve com `Unknown` e largura `255` (HD Graphics 520)
  saía com `max_pcie_lane_count: 255`. Só vale uma largura real (1, 2, 4, 8, 12, 16 ou 32); o resto vira `null`, como a geração.
- **Dica de um chip cujo runtime não mede:** uma placa que já lista um runtime (`cuda:0`, pelo `nvidia-smi`) mas sem Python que
  meça recebe a dica desse runtime: instalar o PyTorch com CUDA (um build que ainda suporte a placa) e apontar
  `set backend-python cuda <python>`. Cada runtime que mede declara o módulo e o que instalar.
- **`set backend-python` confere o que recebe:** recusa um backend que não existe (antes, `xyz` era gravado e nunca usado) e um
  Python que não tem o módulo do backend (`openvino`, `torch`, `onnxruntime`), dizendo o que instalar. O `cuda` passa a ser
  aceito (o PyTorch dele também podia morar noutro ambiente).
- **`explain runs`:** os campos de `logs run` sobrescreviam os de `get runs`, e saíam `status: end event only` e `error_class:
  see explain runs`. Um campo mantém o significado do primeiro comando que o define, e o `error_class` dos eventos lista as classes.
- **TOPS declarados com duas casas decimais:** o driver CUDA e o catálogo do OpenVINO arredondavam para uma casa, e um chip
  pequeno virava 0,7 ou 0,0; agora todos usam duas, como a CPU (a GeForce 930M sai com 0,72 TOPS fp16).
- **Banda declarada da RAM no Linux sem root:** os módulos de memória vinham só do `dmidecode`, que pede root, e a banda da
  CPU (e da GPU integrada e da NPU, que usam a RAM) saía `null`. Agora vêm da tabela DMI que o udev do systemd já lê e deixa
  legível para todos (`/run/udev/data/+dmi:id`, senão `udevadm info`); slot vazio fica de fora.
- **GPU NVIDIA Maxwell (5.x) sem TOPS declarado:** a GeForce 930M (5.0) saía com `-`, porque a tabela por arquitetura
  começava na 6.0. A 5.0 e a 5.2 não têm fp16 rápido nem produto escalar int8: o fp16 roda como fp32 (128 núcleos × 2 por SM)
  e o int8 fica `null`; a 5.3 (Tegra X1) faz fp16 no dobro do fp32.
- **`run benchmark ai` com OpenVINO não estoura mais a memória:** numa CPU com cache grande (504 MB de L3, matriz de 1024 MB),
  a medida passava de 13 GB de RAM e o sistema a matava, e a linha do chip dizia só "timeout or crash". O teste int4 e a matriz
  da banda deixaram de fazer cópias inteiras (1024 MB: de mais de 13,6 GB para 9,4 GB), e só entram os tamanhos cuja medida
  cabe na RAM livre; se nenhum couber, a medida não começa e o chip traz `problem` e `hint` dizendo quanto falta
  ([ADR-0014](docs/adr/0014-medida-cabe-na-ram-livre.md)).
- **CPU de servidor em máquina virtual (Linux):** sem `cpufreq` (comum em VM), o `base_clock_mhz` saía `null` e, com ele,
  o TOPS declarado da CPU. Agora vem do `cpufreq`, senão do `@ N GHz` do nome, senão (só dentro de um hipervisor) do `cpu MHz`
  fixo do `/proc/cpuinfo`; numa máquina física esse último continua fora, porque é o clock do momento.
- **`precisions` com `fp16`:** uma CPU com `avx512_fp16` calcula fp16 nativamente e passa a listar `fp16`.
- **`run benchmark ai` sem runtime diz o motivo na tabela:** a linha do chip saía só com `-` e `checked: False`; o motivo
  estava só no `-o json`, e a dica mandava olhar o `hint` do `get devices`, vazio para a CPU. A tabela ganha as colunas
  `problem` e `hint`, e a dica diz qual runtime mede aquele tipo de chip e como apontar para ele (`set backend-python`).
- **`get runs`, `get health` e `logs run` com um `--log` que não existe são erro:** antes respondiam `healthy: True` com zero
  execuções, como se estivesse tudo bem. Agora saem com código 2, `error: log not found` e a dica para conferir o caminho;
  `logs run --follow` continua podendo esperar o log nascer.
- **Valores de várias linhas não quebram mais as tabelas:** um traceback em `problem` espalhava as linhas por baixo das outras
  colunas. Na tabela, as linhas se juntam com ` | ` na mesma linha; o `-o json` mantém o texto como está.
- **`run benchmark memory` e `disk` gravam com `--file`:** aceitavam a opção e não gravavam nada. Agora gravam o resultado,
  como o `ai`, e uma opção de outro benchmark (`--seconds` no `memory`, `--size-mb` ou `--folder` no `ai`) é erro com a lista
  das opções que aquele benchmark aceita, em vez de ser ignorada em silêncio.
- **`explain backend-python` e `explain python-search` descrevem os campos:** os dois `set` devolvem a configuração
  (`file`, `backend_python`, `python_search`), mas o `explain` deles saía sem nenhum campo.
- **TOPS declarados de placas Turing sem Tensor Cores:** a capacidade 7.5 também é a dos chips Turing sem Tensor Cores (TU116 e
  TU117: GeForce GTX 16xx, MX450, MX550, T400 a T2000), que eram declarados pela taxa dos Tensor Cores. A GeForce MX450 saía com
  45,16 TOPS int8 e 22,58 fp16, quatro vezes a taxa dos seus núcleos (11,29 e 5,64); mediu 2,73 e 0,46. Com menos de 30 SMs, uma
  placa 7.5 conta a taxa dos núcleos: fp16 ao dobro do fp32 e int8 pelo produto escalar de 4 vias, e o `declared_source` diz
  `without tensor cores`.
- **Tab no `run benchmark`:** `run benchmark disk -<Tab>` oferecia as opções de todos os benchmarks (`--backend`, `--seconds`), que
  o `disk` então recusava. Depois do nome, o Tab oferece só as opções daquele benchmark, no PowerShell e no bash.
- **Descrição do `max_pcie_lane_count`:** dizia "the most PCIe lanes of its link", mas o campo é o máximo que o chip suporta: a
  GeForce MX450 de um notebook mostra 16 e a placa-mãe a liga em x4, o que o Windows não informa no inventário. O `explain` diz
  isso e aponta o `pcie_lane_count` do `get usage`, sob carga.
- **`describe device` e `logs run` com mais de um nome:** `describe device gpu.0 gpu.1` mostrava só o `gpu.0` e descartava o
  `gpu.1` sem aviso (código 0), e `logs run a b` fazia o mesmo com as execuções. Um segundo nome passa a ser erro, com a dica de
  como ver vários (`get devices <ids> -o wide`, `get runs <runs> --log ...`).
- **`set backend-python` com palavras a mais:** um caminho com espaço e sem aspas (`C:\Program Files\...`) chega ao comando em duas
  palavras, e o erro dizia `missing backend or python`, embora os dois estivessem lá. Palavras a mais têm o seu próprio erro, e a
  dica pede aspas no caminho.
- **`completion` sem o shell:** dizia `unsupported shell: ` (um nome vazio); agora diz `missing shell`, como o `explain` sem
  recurso.
- **Cache L2 pequeno no `check` do CUDA:** o texto da banda arredondava o L2 em MB inteiros, e a MX450 (512 KB) aparecia com
  "twice the 0 MB L2". Um cache abaixo de 1 MB mostra a fração (`0.5 MB`).

### Testado neste hardware
VM Linux x86-64 de nuvem: Xeon Family 6 Model 173 (4 vCPUs, AMX int8/bf16, AVX-512 com FP16, VNNI), 504 MB de L3 do
host, 16 GB de RAM, sem swap, sem GPU nem NPU, sem `cpufreq` e sem DMI (sem módulos de RAM); Python 3.13, OpenVINO 2026.5 num
venv separado (`set backend-python openvino`).
- **Suíte:** 375 testes passaram, 17 pulados (os de Windows e os que pedem PyTorch). A varredura de todos os comandos
  na máquina real virou teste de integração e roda no CI (Windows e Linux); contra o código anterior a estas correções, ela
  acusa 6 falhas.
- **Todos os comandos:** 95 verificações, nenhuma falha. São os 13 comandos de `api-resources` mais `version`, `help`,
  `completion` e `explain` de cada recurso, em `table`, `wide` e `json`; cada JSON e cada arquivo gravado (`scan devices`,
  benchmarks) foram conferidos contra `contract.json`, e os caminhos de erro (comando, dispositivo, opção e formato
  desconhecidos, `--log` ausente) saíram com código 2 e `{error, hint}`.
- **Inventário:** `cpu.0` com `base_clock_mhz` 2300, `cache_mb` 504.0, `precisions` fp32, fp16, bf16, int8; backend `openvino`.
- **Capacidade declarada:** 18,84 TOPS int8 e 9,42 TOPS fp16 (4 núcleos × 2,3 GHz × AMX).
- **`run benchmark memory`:** 23,6 GB/s de cópia (47,2 GB/s de leitura + escrita), 4 threads, conferido por sha256.
- **`run benchmark disk`:** 863 MB/s de escrita e 1495 MB/s de leitura sem cache do SO, conferido por sha256.
- **`run benchmark ai` (OpenVINO na CPU, matriz de 1024 MB):** int8 5,32 TOPS, fp16 3,71 TOPS, banda 48,9 GB/s, int4 9,6 GB/s
  de pesos; teto de 29,6 tokens/s para 3B, 12,7 para 7B e 6,4 para 14B em int4; score 754, tudo conferido. Entre rodadas o
  int8 variou de 5,3 a 5,8 TOPS e a banda de 38 a 49 GB/s (VM compartilhada).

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

