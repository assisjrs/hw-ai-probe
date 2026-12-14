# ADR-0015: O bloco do benchmark de memória segue o cache da máquina e cabe na RAM livre

Data: 2026-12-13

## Status
Aceito

## Contexto
O `run benchmark memory` copia um bloco várias vezes e divide os bytes pelo tempo. Um bloco pequeno demais não mede a RAM: com a
origem e o destino ainda perto do cache da CPU, a medida mistura o cache e o custo fixo de cada cópia (threads, chamadas). O ponto
em que o bloco deixa de enganar depende da máquina: um corte fixo serve a um cache e erra em outro. Um bloco grande demais, por sua
vez, é alocado duas vezes e pode passar da RAM livre: num sistema que empresta memória que não tem, a máquina vai para o swap.

O ADR-0007 usa 2× o maior cache como piso da banda medida pelo benchmark de IA, mas lá o piso só escolhe a menor matriz de uma
série de tamanhos, e vale o melhor tamanho que conferiu; aqui há um único bloco, e o número que sai é o dele.

## Decisão
- O menor bloco que mede a RAM é `CACHE_FACTOR` (8) × o maior cache da CPU de quem roda; sem cache conhecido, `RAM_BLOCK_MB` (64).
- Sem `--size-mb`, o bloco é `DEFAULT_BLOCK_MB` (128) ou esse limite, o maior, até `MAX_DEFAULT_BLOCK_MB` (1024, para continuar um
  teste rápido) e dentro da RAM livre.
- Um bloco abaixo do limite sai com uma nota que diz o limite, o cache e o que fazer, sem pedir um tamanho que não caberia.
- Um bloco cujas duas cópias passam de `FREE_MEMORY_SHARE` (75%) da RAM livre é recusado antes de alocar, com o maior que cabe.

## Alternativas
- 2× o cache, como no ADR-0007: com L3 de 4 MB, 8 MB ainda deram 7,4 GB/s contra 9–10 GB/s a partir de 32 MB (abaixo).
- Um corte fixo (64 MB): erra numa CPU de cache grande (um servidor de 504 MB de L3 mediria o cache com 128 MB).
- Sem teto no bloco padrão: nesse servidor o padrão seria 4 GB, alocado duas vezes e conferido por sha256; deixa de ser rápido.

## Consequências
- O número do `memory` é comparável entre máquinas de caches diferentes; abaixo do limite, a nota avisa.
- Numa CPU de cache enorme o padrão para em 1024 MB, com nota; medir a RAM ali pede `--size-mb`.
- Com pouca RAM livre o bloco encolhe e a nota diz por quê; com quase nenhuma, a medida nem começa.

## Evidência
i7-6500U (L3 de 4 MB, DDR3-1600 de um canal, 12,8 GB/s teóricos), leitura+escrita: 8 MB 7,40 GB/s; 16 MB 9,03; 32 MB 9,81;
64 MB 8,73; 128 MB 10,26; 256 MB 9,65. A partir de 8× o L3 o número estabiliza na faixa da RAM.

## No código
`hw_ai_probe/benchmarks.py` (`CACHE_FACTOR`, `RAM_BLOCK_MB`, `MAX_DEFAULT_BLOCK_MB`, `FREE_MEMORY_SHARE`, `ram_block`, `memory`);
`tests/unit/test_benchmarks.py` (`test_the_ram_block_follows_the_cpu_cache_of_the_machine`,
`test_the_memory_notes_and_hints_never_ask_for_what_does_not_fit`).
