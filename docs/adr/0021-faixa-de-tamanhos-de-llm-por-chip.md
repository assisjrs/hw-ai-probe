# ADR-0021: Cada chip mostra uma faixa de três tamanhos de LLM, os maiores que cabem na sua memória

Data: 2026-12-14

## Status
Aceito

## Contexto
O ADR-0010 calcula o teto de tokens/s para os mesmos cinco tamanhos em todo chip: 3B, 7B, 14B, 32B e 70B. Um chip pequeno saía
todo `null` (uma placa de 2 GB não cabe nem o 3B, e ainda roda bem modelos de 0,5B a 1,5B), e um chip grande não dizia nada acima
de 70B, embora caibam modelos bem maiores em centenas de GB de memória unificada. A tabela mostrava uma coluna fixa (7B), vazia
para os chips pequenos. Este ADR substitui o ADR-0010 na lista de tamanhos; o resto do que ele decidiu continua valendo, e fica
aqui: o teste int4 que só conta com os pesos em int4, o teto = melhor banda conferida ÷ pesos (meio byte por parâmetro + 10%) e a
folga de 1 GB (`MEMORY_HEADROOM_MB`) para o contexto, as ativações e o runtime.

## Decisão
- A escada de tamanhos, por número de parâmetros, sem nome de modelo: 0,5B, 1B, 1,5B, 3B, 7B, 14B, 32B, 70B, 120B, 235B, 405B e
  671B (`LLM_SIZES_BILLIONS`).
- Cada chip mostra uma faixa de três tamanhos (`LLM_BAND_SIZE`): os três maiores que cabem na sua memória, com a folga de 1 GB do
  ADR-0010. Quando cabem menos de três (ou a memória é desconhecida), a faixa é a dos três menores, e os que não cabem saem `null`.
  A faixa depende só da memória; os valores, da banda conferida (sem ela, `null`).
- Os campos fora da faixa do chip não aparecem (`num?*` no contrato). `0.5` vira `0_5` no nome do campo:
  `llm_0_5b_int4_tok_s`, `llm_1_5b_int4_tok_s`.
- A tabela do `run benchmark ai` mostra uma coluna para cada tamanho que algum chip tem, em ordem de tamanho; o console aceita
  colunas que dependem das linhas, e o `-o wide` as põe primeiro, na mesma ordem.

## Alternativas
- Mostrar todos os doze tamanhos em todo chip: a maioria sairia `null`, e a tabela ficaria larga demais.
- Uma lista (`[{billions, tok_s}]`) em vez de um campo por tamanho: o leitor teria de percorrer a lista para achar um tamanho, e
  a tabela não teria uma coluna por tamanho.
- Centrar a faixa no maior tamanho que cabe (um acima, que não cabe, e um abaixo): uma das três colunas seria sempre `null`.

## Consequências
- Chips diferentes trazem campos diferentes: quem lê a saída procura o tamanho que quer e trata a ausência como "fora da faixa
  deste chip".
- Um tamanho novo na escada pede o campo no contrato e o texto do `explain`; um teste confere os dois.

## Evidência
Na máquina de referência i7-4500U · GT 740M · HD 4400, com as bandas medidas: a GT 740M (2 GB, 5,3 GB/s) saía sem nenhum tamanho
e passa a mostrar 0,5B, 1B e 1,5B (19,3, 9,6 e 6,4 tok/s); a HD 4400 (4 GB, 0,7 GB/s), 1B a 3B; a CPU (8 GB, 8,8 GB/s), 1,5B a 7B
(10,7, 5,3 e 2,3 tok/s). Com 512 GB de memória unificada, a faixa é 235B, 405B e 671B (369 GB de pesos em int4).

## No código
- `hw_ai_probe/ai.py` (`LLM_SIZES_BILLIONS`, `LLM_BAND_SIZE`, `llm_band`, `llm_tokens`, `llm_key`, `llm_columns`)
- `hw_ai_probe/commands.py` (`AI_COLUMNS`, os textos de `explain`), `hw_ai_probe/console.py` (`table`)
- `hw_ai_probe/contract.json` (`ai_row`)
- `tests/unit/test_ai.py::test_each_chip_gets_the_three_largest_llm_sizes_that_fit`
