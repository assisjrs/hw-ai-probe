# ADR-0016: Uma precisão que o chip não roda nativamente fica de fora, sem reprovar a medida

Data: 2026-12-13

## Status
Aceito

## Contexto
Pelo ADR-0013, a linha de um chip só sai `checked: true` quando cada medida conferiu, e um teste que não rodou também reprova. Muitos
chips não têm int8 nativo: o runtime o emula em fp16/fp32 (que não conta) ou nem o oferece. Uma GPU integrada de 2015 e uma GPU
dedicada sem int8 saíram `checked: false` com `problem: null`, e a máquina inteira também: parecia que uma medida tinha falhado e
não dizia qual, embora cada número mostrado tivesse conferido contra o NumPy.

## Decisão
- Uma precisão de `NATIVE_ONLY` (int8) que o runtime mostra não rodar nativamente fica de fora: sem número, e sem reprovar a linha.
  Conta como "não nativa" quando o runtime a relata emulada, ou quando cada teste dela rodou em outra precisão ou não deu resultado
  (indisponível, não compilou).
- O `check` diz qual precisão ficou de fora e com que runtime.
- Um teste que rodou e passou da tolerância continua reprovando a linha: isso é falha, não ausência.
- Uma linha sem nenhuma medida conferida não sai conferida.

## Alternativas
- Manter a regra do ADR-0013 sem exceção: a saída continua dizendo "reprovado" para um chip sem defeito, e o leitor não tem como
  separar um chip sem int8 de uma medida errada.
- Pôr a falta do int8 em `problem`: `problem` é "não deu para medir", e o chip foi medido.
- Declarar no plugin quais precisões cada chip tem: duplicaria o que o runtime já mostra ao rodar.

## Consequências
- `checked: false` volta a significar que algum número falhou ou que uma medida essencial não rodou.
- Entre runtimes do mesmo chip, um sem int8 nativo e outro com int8 conferido saem ambos conferidos; o score decide (o do int8
  costuma ser maior).

## Evidência
Mesma máquina, um chip e um runtime por vez: GPU integrada de 24 EUs com OpenVINO, int8 emulado em fp32 e fp16 0,42 TOPS conferido;
GPU dedicada de compute capability 5.0 com CUDA, int8 "CUBLAS_STATUS_NOT_SUPPORTED" e fp16 0,5 TOPS e 12,8 GB/s conferidos. Ambas
saíam `checked: false`, `problem: null`.

## No código
`hw_ai_probe/ai.py` (`NATIVE_ONLY`, `_not_native`, `_from_runtime`); `tests/unit/test_ai.py`
(`test_a_chip_without_native_int8_still_checks_and_says_why`, `test_emulated_int8_does_not_count_and_the_unreported_one_counts_with_a_note`).
