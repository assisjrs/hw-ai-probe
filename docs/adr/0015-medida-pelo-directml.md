# ADR-0015: A medida de IA pelo DirectML roda só na GPU e sem cálculo antecipado

Data: 2026-12-14

## Status
Aceito

## Contexto
Numa máquina de 2013 (i7-4500U, GeForce GT 740M Kepler, HD Graphics 4400 Haswell), nenhuma GPU podia ser medida: o PyTorch atual
não tem mais `sm_35` e o OpenVINO atual não lista a HD 4400. As duas têm driver DirectX 12, e o ONNX Runtime com DirectML roda
nelas. Mas o ONNX Runtime esconde três armadilhas que dão um número errado que ainda confere com o NumPy:

- **Fallback silencioso para a CPU:** um nó que a GPU não executa vai para a CPU sem aviso. Nas duas GPUs, um matmul fp16 virou
  4 nós na CPU (as conversões e o próprio matmul): o "fp16 da GPU" era o processador.
- **Cálculo antecipado (constant folding):** os operandos são inicializadores do modelo (carregados na GPU uma vez, sem cópia a cada
  execução). Com as otimizações padrão, o ONNX Runtime calcula o matmul inteiro na CPU ao carregar o modelo, e cada execução só
  devolve o resultado guardado.
- **Um adaptador por processo:** no ONNX Runtime 1.24, depois de uma sessão no adaptador 0, o adaptador 1 falha no mesmo processo
  ("Failed to find allocator"); a saída presa à GPU (`bind_output`) também falha fora do adaptador 0.

## Decisão
- Toda sessão pede só o DirectML no adaptador do inventário e recusa o fallback (`session.disable_cpu_ep_fallback`): o que a GPU
  não executa sozinha falha em vez de rodar na CPU.
- As sessões rodam sem otimizações de grafo (`ORT_DISABLE_ALL`): nada é calculado antes de medir.
- Se a GPU não roda um matmul fp16 sozinha, os testes fp16 rodam em fp32 e o resultado diz isso (`fp16_runs_as: fp32`, e o motivo
  no `check`), como o OpenVINO numa CPU sem fp16.
- Cada execução devolve só o máximo e a soma de cada linha/canal (como no OpenVINO): a cópia do resultado inteiro mediria o
  barramento numa GPU rápida.
- Um processo por adaptador, como nos outros runtimes; a saída volta à RAM pela execução normal.
- `int8_runs_as` fica `null`: o DirectML não diz se o int8 roda em unidades int8 ou emulado.
- A banda só usa matrizes de pelo menos o dobro do maior cache de GPU conhecido (`LARGEST_GPU_CACHE_MB`, 128 MB: RX 6900), porque
  o DirectML não informa o cache da placa (ADR-0007); se nenhuma couber na RAM livre, a maior que couber (ADR-0014).

## Alternativas
- Só ler `get_providers()` para saber onde rodou: lista o DirectML mesmo quando os nós foram para a CPU.
- Desligar só o constant folding (`disabled_optimizers=['ConstantFolding']`): mesmo resultado que `ORT_DISABLE_ALL` aqui, com uma
  regra a mais para manter; as duas formas deram os mesmos tempos e erros.
- Mandar os operandos como entradas a cada execução: mede a cópia RAM → GPU junto com o cálculo.
- Saída presa à GPU (`IOBinding`): falha fora do adaptador 0 no ONNX Runtime 1.24.

## Consequências
- GPUs antigas que outros runtimes abandonaram passam a ter TOPS e banda medidos e conferidos.
- Uma GPU sem fp16 mostra a taxa de fp32, rotulada; uma GPU com int8 errado fica com o int8 de fora e a linha `checked: false`.
- Numa placa com cache maior que 128 MB, a matriz de 256 MB pode ainda caber no cache; a constante sobe com a placa nova.
- Cada teste é uma execução síncrona: numa GPU muito rápida, a latência de envio pesa no TOPS (o CUDA agrupa 5 execuções).

## Evidência
i7-4500U, GT 740M (driver 369.09), HD 4400 (driver 20.19.15.4835), Windows 10, ONNX Runtime 1.24.4 com DirectML:
- fp16 com fallback permitido: "All nodes placed on [CPUExecutionProvider]. Number of nodes: 4" nas duas GPUs.
- matmul 1024 com inicializadores, otimizações padrão: 0,48 "TOPS" e 4,4 ms nas duas GPUs (inclusive na HD 4400, que faz 0,022 em
  fp32); sem otimizações: GT 740M 0,11 TOPS, HD 4400 0,022 TOPS.
- `MatMulInteger` (int8) sem cálculo antecipado, com entradas de verdade: errado já em 64 × 64 (lixo na GT 740M, zeros na HD 4400).
- Medida final (`run benchmark ai gpu.0 gpu.1 --backend directml`, 227 s): GT 740M 0,197 TOPS (fp16 como fp32) e 5,2 GB/s;
  HD 4400 0,025 TOPS e 0,7 GB/s; int8 rejeitado nas duas.

## No código
- `hw_ai_probe/inventory/backends/directml.py` (`measure`, `LARGEST_GPU_CACHE_MB`)
- `hw_ai_probe/inventory/backends/_measure_directml.py` (`_session`, `_float_type`, `_case`, `_check`)
- `hw_ai_probe/ai.py` (`host_bandwidth_sizes`)
- `tests/unit/test_measure_directml.py`
