# ADR-0007: Banda de memória em vários tamanhos, acima do cache

Data: 2026-12-12

## Status
Aceito

## Contexto
A banda de memória é o gargalo da geração de texto de um LLM. Medi-la com uma matriz pequena mede o cache; com uma matriz
grande demais, alguns runtimes trocam de caminho e a "banda" cai por software, não pela memória.

## Decisão
A banda é medida com matriz × vetor em vários tamanhos (64, 128, 256 e 512 MB), só os que têm pelo menos o dobro do maior
cache conhecido (o L3 da CPU; numa placa, o L2 dela). Vale o melhor tamanho que conferiu.

## Alternativas
- Um tamanho fixo: o certo para um chip é o errado para outro.
- A banda teórica (velocidade × largura do barramento): é o teto, não o que a conta alcança; continua disponível como declarada.

## Consequências
- A etapa de banda leva mais tempo (vários tamanhos).
- Uma máquina com cache enorme mede com matrizes maiores (a próxima potência de 2 acima do dobro do cache).

## Evidência
Numa GPU integrada, a matriz de 128 MB deu 45 GB/s e a de 512 MB deu 7 GB/s: o runtime trocou de caminho com os pesos grandes.

## No código
- `hw_ai_probe/ai.py` (`BANDWIDTH_SIZES_MB`, `bandwidth_sizes`)
- `hw_ai_probe/inventory/backends/_measure_openvino.py` e `_measure_cuda.py` (`_bandwidth`)
