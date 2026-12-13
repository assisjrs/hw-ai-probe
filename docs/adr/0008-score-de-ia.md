# ADR-0008: Score de IA do chip e da máquina

Data: 2026-12-12

## Status
Aceito

## Contexto
Comparar chips e máquinas pede um número só, mas a IA tem três gargalos: computação (TOPS), banda de memória e quanto cabe na
memória. Um número que olha só um deles engana: TOPS altos com pouca memória não rodam um modelo grande.

## Decisão
- Score do chip = 1000 × raiz cúbica de (TOPS ÷ 10 × banda ÷ 100 GB/s × eixo da memória), contra uma referência fixa
  (10 TOPS, 100 GB/s, 8 GB = 1000), que vale para máquinas antigas e futuras.
- TOPS é a média geométrica do int8 e do fp16 que conferiram.
- O eixo da memória é linear até 8 GB e depois soma 1 a cada vez que a memória dobra (16 GB = 2, 32 GB = 3, 64 GB = 4,
  128 GB = 5).
- A máquina tem o melhor score, o dispositivo dele e a soma; e os TOPS somados (medidos e declarados).

## Alternativas
- Memória linear sem limite: uma CPU com 128 GB passava uma placa muito mais rápida.
- Memória com teto (versão anterior, até 32 GB): 128 GB valia o mesmo que 32 GB.

## Consequências
- Limite conhecido: no Linux, uma GPU integrada da AMD que informa só a pequena reserva de VRAM da BIOS (sem `shared_memory`)
  conta como placa dedicada, com essa memória pequena; falta um jeito confiável de detectar a APU.
- A soma por domínio mede tarefas independentes em paralelo: duas placas de 8 GB não equivalem a uma de 16 GB para um modelo só.
- A soma da máquina vai por domínio de memória: cada placa dedicada conta à parte e, de CPU, GPU integrada e NPU, que dividem a
  RAM e o barramento, conta o melhor (`dominios_de_memoria`). Os TOPS somados continuam somando todos: a computação roda em paralelo.
- Mudar a fórmula muda todos os scores: exige subir a versão do contrato (ADR-0005).
- Desde a 0.2.0 a memória do eixo depende do tipo de chip (`FRACAO_COMPARTILHADA` = 0,5): a CPU usa a RAM inteira, a placa
  discreta usa a memória dedicada, e a GPU integrada e a NPU, que dividem a RAM com o sistema, recebem até metade dela (a maior
  entre a memória que o sistema informa para o chip e essa metade). Antes disso a fórmula não fazia essa distinção.

## No código
- `hw_ai_probe/ia.py` (`REFERENCIA`, `eixo_memoria`, `score_chip`, `score_maquina`)
- `testes/unidade/test_ia.py`
