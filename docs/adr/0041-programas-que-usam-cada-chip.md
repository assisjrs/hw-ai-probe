# ADR-0041: Os programas que usam cada chip vêm dos contadores por processo do Windows

Data: 2026-12-27

## Status
Aceito

## Contexto
`get usage` diz que um chip está ocupado, mas não por quem. `gpu_usage.read_now()` (ADR-0040) lista só os processos das placas NVIDIA, e no
Windows o driver não informa a memória de cada um. Falta a resposta para as GPUs de outras marcas, as integradas e as NPUs.

O Windows tem contadores por processo: `GPU Engine`, que a biblioteca já lê e soma por chip, e `GPU Process Memory`. A instância traz o pid
e o LUID do adaptador. Eles têm um limite conhecido: sob uma carga de CUDA que o `nvidia-smi` mostra em 98%, todos os motores da
placa podem aparecer em 0%.

## Decisão
- Um módulo próprio, `device_processes`, e um comando, `get device-processes`: uma linha por programa em cada chip, inclusive os parados.
- Os ids são os de `get usage`, ligados pelo LUID. Um adaptador que ninguém lista fica com `device` nulo; o de software fica de fora.
- O uso de um programa é o do seu motor mais ocupado, a mesma regra do chip.
- Zero é medido e nulo é desconhecido. Se a ferramenta da placa mostra mais uso que os contadores (`UNSEEN_LOAD_PCT`), o uso de todos os
  programas daquela placa fica nulo: a carga que falta pode ser de qualquer um.
- Sem nenhuma leitura possível, a função dá `Error`. A lista vazia só quer dizer que ninguém usa os chips.
- Fora do Windows, os processos vêm de `gpu_usage.read_now()`, com a memória e sem o uso.

## Alternativas
- Juntar tudo em `gpu_usage.read_now()`: quem o usa procura programas que calculam na placa, e passaria a receber também a área de trabalho.
- Pôr a lista em cada linha de `get usage`: mudaria uma saída já publicada e deixaria a tabela ilegível.
- Mostrar o 0% dos contadores mesmo com a placa ocupada: diria que está livre um chip que não está.
- Repartir a carga que falta entre os programas: seria um palpite.

## Consequências
- Cada leitura espera 0,5 s entre duas amostras (`COUNTERS_WINDOW_S`), porque o uso é uma taxa.
- As duas leituras da placa não são do mesmo instante. Uma carga que muda entre elas pode deixar o uso nulo naquela leitura.
- A soma da memória dos programas pode passar a do chip, porque eles compartilham parte dela. A Microsoft documenta que, no Windows 10,
  `GPU Process Memory` pode mostrar mais memória dedicada que a real.
- Em espera moderna, com a tela desligada, o Windows já mostrou 0% numa GPU integrada ocupada. Sem outra fonte para comparar, esse zero passa.
- Ficam sem cobertura as GPUs AMD e Intel e as NPUs no Linux.

## Evidência
A placa a 98% com os contadores em 0% está registrada em `docs/reference-machines/`. Os contadores por processo foram provados só com
dados simulados.

## No código
`hw_ai_probe/device_processes.py`, `hw_ai_probe/usage.py` (`pdh_counters`, `device_ids`), `hw_ai_probe/commands.py`, `hw_ai_probe/contract.json`
(versão 5); `tests/unit/test_device_processes.py`.
