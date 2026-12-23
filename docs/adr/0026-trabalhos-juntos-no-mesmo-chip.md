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
- A memória pedida é a que a cópia ocupa de fato, lida por quem a abriu (a memória da placa, ou a RAM num chip que a compartilha). A
  primeira cópia recebe mais matrizes até a leitura chegar ao pedido, e as cópias seguintes já começam com a mesma quantidade. Contar pelo
  tamanho dos números não serve: o runtime guarda cada matriz mais de uma vez, e 500 MB pedidos ocupavam 1324 MB numa CPU, 1552 MB numa
  GPU integrada e 1939 MB numa NPU (OpenVINO 2026.5). Onde nada lê a memória, vale o tamanho das matrizes.
- Num chip que usa a RAM, a memória de uma cópia é pelo menos a que o processo dela ocupa: a RAM livre do sistema se mexe com tudo o
  mais que roda, e uma cópia já saiu com 0 MB.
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
  `hw_ai_probe/inventory/backends/_load_steps.py`
- `tests/unit/test_concurrency.py`, `tests/unit/test_load_steps.py`, `tests/integration/test_load_job_real.py`
