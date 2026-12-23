# ADR-0026: Quantos trabalhos cabem juntos num chip se mede com cópias em processos próprios

Data: 2026-12-23

## Status
Aceito

## Contexto
O `run benchmark ai` mede um trabalho sozinho no chip. Quem distribui trabalho também precisa saber o que acontece com dois ou mais ao
mesmo tempo: se cabem, se o total cresce, se o chip se divide por igual e quanto uma execução espera pela vez.

## Decisão
- `run benchmark concurrency` abre 1, 2, 3… cópias (`--copies`, 4 por padrão) do mesmo trabalho sintético, cada uma no seu processo,
  como programas separados fariam. Todas se preparam, avisam que estão prontas e só então começam juntas.
- O trabalho é uma multiplicação de matrizes em fp16, uma execução por vez. Com `--memory-mb`, cada cópia mantém várias matrizes no chip
  e passa por todas elas: a memória fica em uso, e não só reservada. É assim que se responde se dois trabalhos de 5 GB cabem juntos.
- Na CPU com OpenVINO, a memória pedida é contada pelo que o processo ocupa de fato: o runtime guarda cada matriz mais de uma vez
  (cerca de 50 MB para um modelo de 16 MB, OpenVINO 2026.5), e contar pelo tamanho dos números ocupava o triplo do pedido. Nos outros
  chips a conta é pelo tamanho das matrizes; `copy_memory_mb` mostra o que uma cópia tomou.
- Cada cópia confere o resultado contra a CPU antes de começar e confere de novo todas as matrizes no fim. Uma cópia que falha, erra ou
  não termina é o limite do chip, e a medida para ali.
- A saída dá o maior número de cópias que passou (`max_copy_count`), o menor que já chega a 90% da melhor vazão (`useful_copy_count`),
  a vazão da cópia que recebeu menos e da que recebeu mais, e a execução mais longa. Quantos trabalhos pôr no chip continua sendo decisão
  de quem usa a lib (ADR-0001).
- A primeira cópia diz quanta RAM cada processo toma, e um nível que não cabe na RAM livre não é tentado (ADR-0014).

## Alternativas
- Várias filas no mesmo processo: mais simples, mas não mede o custo de um contexto por programa nem a troca entre eles.
- Um comando só para a divisão da GPU entre processos: seria a mesma medida; as colunas da cópia mais lenta, da mais rápida e da
  execução mais longa já respondem.

## Consequências
- A vazão é a deste trabalho, não o TOPS do chip: serve para comparar um nível com o outro. O TOPS é o do `run benchmark ai`.
- Só mede o chip que tem PyTorch com CUDA ou OpenVINO.

## No código
- `hw_ai_probe/concurrency.py`, `hw_ai_probe/chips.py` (`Job`), `JOBS['load']` dos plugins (`_load_cuda.py`, `_load_openvino.py`),
  `hw_ai_probe/inventory/backends/_own_memory.py`
- `tests/unit/test_concurrency.py`, `tests/unit/test_own_memory.py`, `tests/integration/test_load_job_real.py`
