# ADR-0035: Um runtime só mede o chip para o qual foi feito

Data: 2026-12-25

## Status
Aceito

## Contexto
O plugin de GPU do OpenVINO é feito para GPUs Intel, mas também lista uma placa NVIDIA, pelo OpenCL do driver dela. O `run benchmark
ai` media a placa também por ele: minutos de placa ocupada para um número que nunca era o escolhido quando o CUDA media. O plugin já
dizia quais chips o runtime atende (`can_measure`), mas essa regra só valia para as dicas e para os benchmarks `concurrency` e `image`.

## Decisão
- Nenhum benchmark mede um chip com um runtime cujo plugin não o aceita (`MEASURED_TYPES` e `can_measure`). A regra é uma só, em
  `backends.accepts`, e vale também para `--backend`, para o erro dele e para as dicas.
- O OpenVINO aceita CPU de qualquer fabricante e GPU e NPU da Intel. Uma GPU de outro fabricante fica de fora, não só a NVIDIA.
- O inventário não muda: `backends` continua dizendo quem lista o chip, e um programa de quem chama ainda recebe `{openvino}`.

## Alternativas
- Continuar medindo e contar com o prazo do ADR-0020: a medida termina, mas ainda leva minutos numa placa que o CUDA mede em menos.
  Aquele ADR não pulava o chip lento para não perder a informação de que o runtime é lento nele; ela está registrada aqui e nas
  máquinas de referência, e não precisa ser medida de novo em cada máquina.
- Tirar o `openvino` dos `backends` da placa: esconderia que o runtime a alcança, e mudaria a saída de quem já a lê.
- Permitir só quando pedido com `--backend openvino`: uma exceção a mais na regra, para uma medida que não serve de comparação.

## Consequências
- O `run benchmark ai` termina antes numa máquina com placa NVIDIA e OpenVINO; a placa segue medida por CUDA, DirectML e Vulkan.
- `run benchmark ai gpu.0 --backend openvino` numa placa dessas é um erro antes de medir, com os runtimes que a medem na dica.
- Uma placa antiga demais para o PyTorch, no Linux, fica só com a banda pelo Vulkan: antes tinha os TOPS, muito baixos, do OpenVINO.
- Um plugin novo que declara `can_measure` passa a valer em todos os benchmarks, sem mudar mais nada.

## Evidência
- GeForce MX450, OpenVINO 2026.5.1: multiplicações de matriz de 325 a 500 vezes mais lentas que pelo CUDA; uma matmul 4096 em fp16
  levou 151,8 s. O `run benchmark ai` da máquina inteira levou 986 s e, na segunda vez, 910 s.
- GeForce 930M, OpenVINO: cerca de 100 vezes mais lenta que pelo CUDA (ADR-0020).
- O tempo do benchmark depois da mudança ainda não foi medido numa placa NVIDIA.

## No código
- `hw_ai_probe/inventory/backends/__init__.py` (`accepts`, `measuring`, `usable`) e o `can_measure` de cada plugin
- `hw_ai_probe/ai.py` (`measure`), `hw_ai_probe/chips.py` (`runtimes_of`), `hw_ai_probe/commands.py` (`_measured_by`)
- `tests/unit/test_runtime_vendor.py`
