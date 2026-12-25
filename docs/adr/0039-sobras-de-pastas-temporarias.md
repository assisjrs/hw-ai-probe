# ADR-0039: O próximo benchmark remove as pastas temporárias que um anterior não conseguiu remover

Data: 2026-12-25

## Status
Aceito

## Contexto
O `benchmark_process` e o `run benchmark custom` usam uma pasta temporária e a removem no fim. No Windows, um arquivo que um processo ainda
segura não pode ser removido. Quando um processo preso no driver não morre (ADR-0037), a pasta fica, em silêncio, e nada a removia depois.
O nome dela não dizia de quem era.

## Decisão
- A pasta leva no nome o PID do processo que a criou (`hw-ai-probe-<pid>-…`), como os outros temporários da biblioteca.
- Antes de criar a sua, cada benchmark remove da pasta temporária do sistema o que tem esse nome, é de um processo que já acabou e não muda há
  mais de 24 horas (`STALE_S`).
- O que não puder ser removido fica para a próxima vez, sem erro.

## Alternativas
- Só tentar de novo por alguns segundos no fim: não resolve o processo que não morre, que é o caso em que a pasta sobra.
- Remover pela idade, sem olhar o PID: apagaria a pasta de um programa que mede há dias.
- Remover assim que o dono acaba, sem esperar 24 horas: um filho dele pode ainda estar trabalhando na pasta.

## Consequências
- Um PID reaproveitado por outro programa só adia a remoção.
- As pastas das versões até a 0.5.0, sem PID no nome, não são reconhecidas e ficam.
- Um programa que nunca termina não remove as suas próprias sobras; o próximo programa remove.

## No código
`hw_ai_probe/temporary.py` (`folder`, `remove_stale`, `STALE_S`), `hw_ai_probe/benchmarks.py` (`SCRATCH_START`, `scratch_prefix`); `tests/unit/test_temporary.py`.
