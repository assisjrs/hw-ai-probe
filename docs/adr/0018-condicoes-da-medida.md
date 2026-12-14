# ADR-0018: O resultado diz em que condições mediu: perfil de energia e temperaturas

Data: 2026-12-13

## Status
Aceito

## Contexto
Num notebook, o mesmo chip mede números bem diferentes conforme o plano de energia (o clock segue o perfil) e conforme a
temperatura (perto do limite, o chip reduz o clock). O resultado do benchmark de IA já dizia se a máquina estava na tomada
(`power_source`, ADR-0006), mas não o perfil de energia nem a temperatura: rodando um chip por vez, as temperaturas só foram
acompanhadas por fora da ferramenta, com um script à parte. O log das execuções (sentinel) também só dizia se a execução estava
viva: um trabalho que esquentou a GPU até o limite parecia igual a qualquer outro.

## Decisão
- `run benchmark ai` traz `power_profile` e `power_profile_source`: no Windows, o plano de energia ativo (os planos de fábrica pelo
  nome em inglês, pelo id, porque o Windows traduz os nomes; outro plano é `custom`); no Linux, o perfil do firmware
  (`platform_profile`), senão a preferência de energia da CPU, senão o governor do cpufreq.
- Cada chip do benchmark de IA traz `peak_temperature_c` (o sensor do próprio chip) e `peak_cpu_temperature_c` (a CPU), a maior
  leitura enquanto aquele chip era medido. Os sensores são lidos antes, a cada `TEMPERATURE_EVERY_S` e depois, numa thread; um
  sensor travado é deixado para trás depois de `SENSOR_WAIT_S`, e uma leitura que não é número é ignorada. Um chip sem runtime
  que o meça não tem leitura.
- `usage.temperatures` lê só os sensores, com o inventário já coletado: fora do Windows, o sensor da CPU (hwmon) e os plugins das
  placas, e um plugin só quando alguma placa dele não está em suspensão (perguntar ao utilitário da placa a acordaria e esquentaria
  o cooler que ela divide com a CPU). No Windows, a temperatura da CPU vem dos contadores de desempenho, então é a leitura inteira
  do `get usage` (cerca de meio segundo).
- O sentinel aceita `sensors` (uma função de quem o usa; na biblioteca, `usage.temperatures` com o inventário já coletado), para
  continuar isolado do resto da biblioteca. Lê na partida, no fim e nos heartbeats espaçados por `sensors_every_s`; o estado da execução (runs, health) traz
  `peak_temperatures`, o pico de cada dispositivo.
- Um sensor que falha nunca para a medida nem a execução: a leitura só some.
- Os campos novos sobem o contrato para a versão 2 (a 1 já foi publicada).

## Alternativas
- Ler a temperatura só antes e depois: perde o pico, que é o que explica um número baixo.
- Uma leitura própria de temperatura no benchmark: duplicaria a do `get usage` (DRY).
- Um evento de leitura à parte no sentinel, sem heartbeat: contaria como sinal de vida e esconderia uma execução parada.
- Ler o "modo de energia" do Windows 11 (a sobreposição ao plano, o controle deslizante): a função existe, mas os ids dos modos
  não estão documentados e não houve uma máquina Windows para conferir; fica para quando houver.
- Usar a leitura inteira do `get usage` a cada amostra: 8× mais cara e acordava a placa dedicada mesmo medindo só a CPU.

## Consequências
- Dois resultados de IA da mesma máquina podem ser comparados sabendo o perfil e o calor de cada um.
- Uma GPU integrada sem sensor próprio fica com `peak_temperature_c` nulo; o `peak_cpu_temperature_c` conta por ela, porque divide
  o chip com a CPU.
- Uma execução longa sem saída só tem as leituras da partida e do fim: os sensores vão junto dos eventos que já existem.
- No Windows, um notebook moderno quase sempre tem só o plano "Equilibrado", e o modo de energia por cima dele não aparece:
  `power_profile: balanced` não garante condições iguais. A temperatura da CPU no Windows é a zona térmica ACPI mais quente, que
  pode não ser o próprio chip.
- Só as placas que um plugin de runtime lê têm `peak_temperature_c`; os sensores hwmon de outras GPUs no Linux ainda não são lidos.

## Evidência
Notebook com CPU de 2 núcleos e GPU dedicada de 4 GB, um chip e um runtime por vez, medido por fora: CPU com OpenVINO até 74 °C;
GPU integrada até 65–68 °C na CPU; GPU dedicada com CUDA a 100% e 941 MHz, até 65–66 °C. O perfil da máquina estava em
`performance` (preferência de energia da CPU), ligada na tomada.

Custo da amostragem, na mesma máquina: a leitura leve leva 27 ms (quase tudo o utilitário da placa) contra 229 ms da leitura inteira
do `get usage`; a cada 2 s, é cerca de 1,4% de um núcleo. O benchmark de IA da CPU, que usa todos os núcleos, deu score 121–125 sem
amostragem e 119–125 com ela, em seis rodadas: a diferença fica dentro da variação de uma rodada para outra. O pico registrado (68–70
°C) bateu com o de um monitor externo (69–71 °C).

## No código
`hw_ai_probe/power.py` (`profile`, `linux_profile`, `from_windows_scheme`, `windows_scheme`); `hw_ai_probe/ai.py`
(`TEMPERATURE_EVERY_S`, `_peaks`, `measure`); `hw_ai_probe/usage.py` (`temperatures`); `hw_ai_probe/sentinel.py` (`SENSORS_EVERY_S`,
`Run`, `watch_process`, `state`); `hw_ai_probe/contract.json` (versão 2); testes em `tests/unit/test_power.py`, `test_ai.py`,
`test_usage.py` e `test_sentinel.py`.
