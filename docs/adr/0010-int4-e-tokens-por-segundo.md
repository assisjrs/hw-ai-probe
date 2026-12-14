# ADR-0010: Geração de LLM em int4 e o teto de tokens por segundo

Data: 2026-12-12

## Status
Substituído por ADR-0021

## Contexto
Para gerar cada token, um LLM lê todos os pesos uma vez; os LLMs locais comprimem os pesos em 4 bits. O que limita a geração é
a banda, não os TOPS. Um runtime pode desempacotar os pesos para fp16, e então a banda calculada a meio byte por peso estaria
errada.

## Decisão
- Um teste à parte, fora do score: matriz de pesos int4 × vetor, com o tamanho dos pesos pela regra do cache (ADR-0007).
- O teste só conta se o modelo compilado mostra os pesos em int4; se mostra desempacotados, não conta; se o runtime não mostra
  o formato (GPU e NPU), `runs_as` fica `null` com uma nota.
- O teto de tokens/s por tamanho de modelo (3B a 70B) = melhor banda conferida ÷ tamanho dos pesos em int4 (meio byte por
  parâmetro + 10%); `null` quando o modelo não cabe na memória do chip. Por número de parâmetros, sem nome de modelo.

## Alternativas
- Medir com um LLM de verdade: depende de modelo e runtime (ADR-0001).
- Contar int4 sem conferir o formato dos pesos: a banda poderia sair quatro vezes acima da real.

## Consequências
- O modelo só cabe se sobrar `MEMORY_HEADROOM_MB` (1 GB) para o contexto, as ativações e o runtime: sem essa folga, um 14B em int4
  (7,7 GB) "cabia" numa placa de 8 GB e na prática falta memória.
- O número é um teto: programas reais chegam a uns 60–85% dele (estimativa, sem medida nesta lib); a leitura do prompt
  (prefill) não entra.
- O teste int4 existe só na medida pelo OpenVINO. Nos outros runtimes, os `llm_*_tok_s` saem da banda do teste em fp16 (a maior
  banda conferida do chip), sem conferir o formato dos pesos.

## Evidência
Numa GPU integrada, o int4 leu 66–69 GB/s de pesos contra 48 GB/s em fp16; desempacotados, seriam mais de 250 GB/s, acima do
que a memória entrega, então os pesos ficam comprimidos.

## No código
- `hw_ai_probe/inventory/backends/_measure_openvino.py` (`_int4`, `_int4_weights`)
- `hw_ai_probe/ai.py` (`llm_tokens`, `LLM_SIZES_BILLIONS`)
- `tests/unit/test_ai.py::test_the_chip_uses_the_best_checked_bandwidth_for_the_expectation`
