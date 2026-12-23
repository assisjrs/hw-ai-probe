# ADR-0033: A memória livre inclui o que o sistema ainda pode prometer aos programas

Data: 2026-12-23

## Status
Aceito

## Contexto
O Windows só promete aos programas até um limite (RAM + arquivo de paginação), usem eles a memória ou não. Perto desse limite, um
programa novo falha mesmo com RAM sobrando. A lib lia os dois números na mesma chamada (`GlobalMemoryStatusEx`) e só informava a
RAM livre, e os benchmarks escolhiam o tamanho por ela.

## Decisão
- A linha `memory` de `get usage` e `usage.system_memory()` trazem `commit_available_mb` (o que o sistema ainda pode prometer) e
  `commit_limit_mb` (o limite).
- No Linux, os dois só têm valor com `vm.overcommit_memory=2`, o único modo em que o kernel recusa passar de `CommitLimit`. Nos
  outros modos, e no macOS, são `null`: mostrar o número sugeriria um limite que não existe.
- `usage.free_for_programs_mb()` é o menor entre a RAM livre e o commit livre. O benchmark de memória e a medida de IA (OpenVINO, DirectML e Vulkan) escolhem o
  tamanho por ele. Isto complementa o ADR-0014. O `concurrency` conta o que uma cópia toma de cada um dos dois, separadamente: um
  runtime reserva bem mais do que usa.
- `get processes` mostra quem segura a memória, por commit no Windows e por RAM no Linux, onde o kernel não diz o commit de cada
  processo. No Windows vem da tabela única de `NtQuerySystemInformation`, que não abre os processos e por isso lê todos sem
  administrador.
- O nome é só o do executável, sem pasta nem argumentos, que podem trazer dados pessoais (ADR-0012), e só aparece em
  `get processes`, que ninguém roda sem pedir. O smoke test confere o comando sem mostrar nomes.

## Alternativas
- Mudar o sentido de `memory_available_mb` para o menor dos dois: esconderia qual deles acabou, e o que se faz em cada caso é diferente.
- Abrir cada processo (`GetProcessMemoryInfo`): sem administrador, não lê os de outros usuários nem os do sistema.
- No Linux, dar `VmData` como commit do processo: conta espaço que o kernel não garante, e a ordem enganaria.

## Consequências
- A soma de `commit_used_mb` não fecha com o commit do sistema: a memória que programas dividem e a dos drivers não está em
  nenhum processo.
- O Windows pode aumentar o limite sozinho, ampliando o arquivo de paginação: `commit_available_mb` vale para agora.
- `NtQuerySystemInformation` não tem garantia de estabilidade da Microsoft; se falhar, `get processes` diz que não leu, e o resto da
  lib não depende dela.
- O `run benchmark vram` e a medida de IA com CUDA não olham a RAM nem o commit livres.

## Evidência
Notebook com 32 GB de RAM, Windows 11: 16,4 GB de RAM livre e 3,7 GB de commit livre ao mesmo tempo. No mesmo computador, sem
administrador, abrir cada processo falhou em 182 de 396; a tabela única leu todos em cerca de 5 ms.

## No código
`hw_ai_probe/usage.py` (`system_memory`, `memory_from_status`, `memory_from_meminfo`, `free_for_programs_mb`),
`hw_ai_probe/processes.py` (`read`, `from_windows_table`, `from_proc`), `hw_ai_probe/concurrency.py` (`_too_much`);
`tests/unit/test_system_memory.py`, `tests/unit/test_processes.py` e `tests/integration/test_processes_real.py`.
