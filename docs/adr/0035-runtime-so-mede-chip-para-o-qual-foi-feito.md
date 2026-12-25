# ADR-0035: Um runtime só mede o chip para o qual foi feito, salvo quando pedido

Data: 2026-12-25

## Status
Aceito

## Contexto
O plugin de GPU do OpenVINO é feito para GPUs Intel, mas também lista uma placa NVIDIA, pelo OpenCL do driver dela. O `run benchmark
ai` media a placa também por ele: minutos de placa ocupada para um número que nunca era o escolhido quando o CUDA media. O plugin já
dizia quais chips o runtime atende (`can_measure`), mas essa regra só valia para as dicas e para os benchmarks `concurrency` e `image`.

## Decisão
- Sem pedido, nenhum benchmark mede um chip com um runtime cujo plugin não o aceita (`MEASURED_TYPES` e `can_measure`). A regra é uma
  só, em `backends.accepts`, e vale também para as dicas.
- Com `--backend <runtime>`, ele mede assim mesmo, e o `hint` da linha diz que os números não representam o chip e o que o mede bem.
- Um chip que ninguém mediu diz o que instalar e que o runtime que o alcança pode ser pedido.
- O OpenVINO aceita CPU de qualquer fabricante e GPU e NPU da Intel. A regra vale para a GPU de qualquer outro fabricante, não só a NVIDIA.
- O inventário não muda: `backends` continua dizendo quem lista o chip, e um programa de quem chama ainda recebe `{openvino}`.

## Alternativas
- Continuar medindo e contar com o prazo do ADR-0020: a medida termina, mas ainda leva minutos numa placa que o CUDA mede em menos.
  Aquele ADR não pulava o chip lento para não perder a informação de que o runtime é lento nele; ela está registrada aqui e nas
  máquinas de referência, e não precisa ser medida de novo em cada máquina.
- Tirar o `openvino` dos `backends` da placa: esconderia que o runtime a alcança, e mudaria a saída de quem já a lê.
- Proibir também quando pedido: quem só tem o OpenVINO na máquina não teria como medir a placa.
- Medir sem pedido quando nenhum outro runtime mediu a placa: o número, muito baixo, faria uma placa boa parecer inútil para quem
  escolhe o chip por ele.

## Consequências
- O `run benchmark ai` termina antes numa máquina com placa NVIDIA e OpenVINO; a placa segue medida por CUDA, DirectML e Vulkan.
- `--backend openvino` sem nomear chips mede também a placa, com os minutos que isso leva: foi pedido.
- `concurrency` e `image`, que recusavam o OpenVINO na placa, passam a aceitá-lo quando pedido.
- Uma placa antiga demais para o PyTorch, no Linux, fica só com a banda pelo Vulkan, a menos que se peça o OpenVINO.
- Um plugin novo que declara `can_measure` passa a valer em todos os benchmarks, sem mudar mais nada.

## Evidência
- GeForce MX450, OpenVINO 2026.5.1: multiplicações de matriz de 325 a 500 vezes mais lentas que pelo CUDA; uma matmul 4096 em fp16
  levou 151,8 s. O `run benchmark ai` da máquina inteira levou 986 s e, na segunda vez, 910 s.
- GeForce 930M, OpenVINO: cerca de 100 vezes mais lenta que pelo CUDA (ADR-0020).
- Em placa AMD não há medida: ali a regra vem só de o plugin ser feito para GPUs Intel.
- O tempo do benchmark depois da mudança ainda não foi medido numa placa NVIDIA.

## No código
- `hw_ai_probe/inventory/backends/__init__.py` (`accepts`, `usable`, `foreign_hint`, `on_request_hint`) e o `can_measure` de cada plugin
- `hw_ai_probe/ai.py` (`measure`), `hw_ai_probe/chips.py` (`runtimes_of`, `on_a_runtime`), `hw_ai_probe/commands.py` (`_measured_by`)
- `tests/unit/test_runtime_vendor.py`
