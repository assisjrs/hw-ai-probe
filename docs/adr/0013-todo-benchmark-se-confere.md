# ADR-0013: Todo benchmark se confere: sem medida não conferida

Data: 2026-12-10

## Status
Aceito

## Contexto
Um benchmark que só cronometra pode medir um atalho: uma cópia que não aconteceu, uma leitura servida do cache, um runtime que
devolve um resultado errado rápido. O número sai bonito e não quer dizer nada.

## Decisão
- A medida de memória confere o `sha256` do destino contra o da origem; a de disco, o `sha256` do que foi lido contra o do que
  foi escrito.
- Os testes de IA conferem o resultado contra o NumPy (ADR-0006); um teste que não confere não entra no número nem no score.
- Toda saída de benchmark traz `checked` e uma nota `check` que diz o que foi conferido ou por que reprovou.
- Uma conferência que falha não é escondida: a medida sai marcada como não conferida (ou como erro com dica), nunca como número
  válido.

## Alternativas
- Só cronometrar: mais rápido e mais simples, e sem como saber se o número vale.
- Conferir por amostragem: deixa passar um erro que cai fora da amostra; o `sha256` do bloco inteiro é barato perto da medida.

## Consequências
- O benchmark gasta tempo extra com a conferência (o `sha256` não entra no tempo medido).
- Um chip ou runtime cujo resultado não bate aparece sem medida, e a nota diz por quê.

## No código
- `hw_ai_probe/benchmarks.py` (`memory`, `disk`)
- `hw_ai_probe/ai.py` (`_from_runtime`: só o que conferiu conta)
- `tests/unit/test_benchmarks.py::test_memory_catches_a_copy_that_did_not_happen`
- `tests/unit/test_benchmarks.py::test_disk_catches_an_uncached_read_differing_from_the_write_and_still_deletes`
- `tests/unit/test_ai.py::test_a_measurement_that_failed_the_check_does_not_count`
