# ADR-0034: Cada execução vigiada pode guardar o seu pico de memória

Data: 2026-12-25

## Status
Aceito

## Contexto
Quem decide o que cabe rodar junto precisa saber quanta memória cada trabalho já feito tomou no pior momento. O log do sentinel dizia o
tempo, o erro e as temperaturas, mas não a memória. O `run benchmark custom` (ADR-0030) já media as duas coisas que importam, a RAM da
árvore de processos e o aumento da memória do chip, só para o programa que ele mesmo roda.

## Decisão
- `sentinel.Run` e `sentinel.watch_process` aceitam `memory`, e a biblioteca dá `run_memory.watcher(inventory)`. O sentinel continua
  sem importar o resto da biblioteca, como já era com `sensors` (ADR-0018).
- Os campos são `process_memory_mb` e `device_memory_mb`, os mesmos nomes e o mesmo sentido do `run benchmark custom`. A regra dos dois
  picos fica num lugar só, `run_memory.py`, que o `custom.py` também usa.
- A leitura é numa thread, a cada `MEMORY_EVERY_S` (RAM) e `USAGE_EVERY_S` (chip), e não nos heartbeats, que podem demorar minutos. O
  que o chip já tinha em uso é lido antes de o relógio da execução começar.
- O chip é o `device` da execução. Sem ele, só a RAM é lida.
- O log recebe os picos no evento final (`end` ou `error`) e nos heartbeats em que um pico mudou, para que uma execução morta no meio ainda tenha
  o que se viu. No estado vale o último valor.
- O sistema guarda o pico de RAM de um processo desde que ele nasceu. Num `Run` dentro de um programa que já trabalhava, esse pico só conta
  se crescer durante a execução; no `watch_process`, o programa nasceu para ela e o pico conta inteiro.
- Um campo que não foi lido não aparece, como `peak_temperatures`.

## Alternativas
- Ligado sempre: a memória do chip precisa do inventário, que o sentinel não tem, e quem só quer o log pagaria pelas leituras.
- Ler só nos heartbeats, como as temperaturas: um pico entre dois sinais de vida se perderia, e um programa silencioso não teria leitura.
- `peak_process_memory_mb`: a mesma informação teria dois nomes na saída.
- A memória do chip por processo: os drivers nem sempre dizem (o da NVIDIA no Windows não diz), e o número mudaria de sentido conforme a
  máquina.

## Consequências
- `device_memory_mb` é a diferença do chip inteiro: com outro trabalho no mesmo chip, o aumento dele entra na conta. Para saber quanto um
  trabalho toma, vale a execução em que ele estava sozinho no chip.
- Num `Run` dentro de um programa, `process_memory_mb` é a RAM do programa todo, com o que ele já tinha carregado.
- Um pico de RAM mais curto que o intervalo só aparece se for de um processo só ainda vivo na leitura seguinte; no chip, pode se perder.
- Quem guarda o log de execuções longas não o vê crescer: as leituras ficam na memória só como máximo.
- No macOS não há `process_memory_mb`.

## Evidência
Numa máquina virtual Linux na nuvem, com 86 processos, uma leitura da RAM da árvore leva 0,6 ms de CPU: quatro por segundo são cerca de
0,25% de um núcleo. A leitura dos chips leva 0,2 s de espera e menos de 1 ms de CPU, sem placa na máquina. Falta medir numa GPU e numa NPU.

## No código
`hw_ai_probe/run_memory.py` (`Watch`, `Sampler`, `process_peak_mb`, `growth_mb`, `watcher`), `hw_ai_probe/sentinel.py` (`Run`,
`watch_process`, `state`), `hw_ai_probe/custom.py`, `hw_ai_probe/contract.json` (versão 4); `tests/unit/test_run_memory.py` e
`tests/integration/test_sentinel_real.py`.
