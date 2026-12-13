# ADR-0014: A medida de IA só usa tamanhos que cabem na RAM livre

Data: 2026-12-13

## Status
Aceito

## Contexto
Pelo ADR-0007, a banda é medida com matrizes de pelo menos o dobro do maior cache. Numa VM com 4 vCPUs de um Xeon de 504 MB de
L3, isso dá uma matriz de 1024 MB. A medida do OpenVINO passou de 13 GB de RAM numa máquina de 16 GB e o sistema a matou por falta
de memória: o resultado virou "timeout or crash" e o mesmo corte poderia ter matado outro programa da máquina.

Duas causas: o teste int4 montava a matriz inteira em int8 e depois em float32 duas vezes (~20× o tamanho dos pesos), e a matriz
da banda era sorteada e escalada numa segunda cópia (2×). Mesmo sem essas cópias, o próprio runtime guarda bem mais que os pesos
ao compilar (no OpenVINO 2026.5, numa CPU, o modelo int4 compilado ocupa ~8 bytes de RAM por byte de pesos int4).

## Decisão
- O script de medição não copia à toa: os pesos int4 e a referência em NumPy saem em blocos de linhas (`INT4_BLOCKS`) e a matriz
  da banda é escalada no lugar.
- A lib só pede os tamanhos cuja medida cabe na RAM livre no momento: `tamanho × MEASURE_RAM_PER_MB ≤ memória disponível`. O
  ADR-0007 continua valendo (só tamanhos acima do dobro do cache); este ADR o complementa.
- Se nenhum tamanho acima do cache couber, a medida nem começa: o chip sai com `problem` (o tamanho, a RAM que ele pede e a livre)
  e `hint` (liberar memória e repetir).

## Alternativas
- Só tirar as cópias do script: resolve esta máquina, mas a compilação do runtime ainda pede ~9× o tamanho; numa máquina com menos
  RAM o corte volta.
- Usar um tamanho abaixo do dobro do cache quando o certo não cabe: mediria o cache e daria uma banda falsa (ADR-0007, ADR-0013).
- O próprio script ler a RAM livre: duplicaria a leitura que já mora em `usage` (DRY) e o script roda em outro Python.

## Consequências
- Uma máquina com pouca RAM livre mede menos tamanhos, ou nenhum, e diz por quê em vez de ser morta pelo sistema.
- `MEASURE_RAM_PER_MB` é uma estimativa folgada; se um runtime passar a pedir mais, ela sobe com nova medida.

## Evidência
VM Linux, Xeon (Family 6 Model 173) com 4 vCPUs, 16 GB de RAM, OpenVINO 2026.5 na CPU, pico de RAM do processo de medida:
- antes: 128 MB → 3,6 GB; 1024 MB → passou de 13,6 GB e foi morto;
- depois: 128 MB → 1,3 GB; 1024 MB → 9,4 GB, tudo conferido (int8 5,71 TOPS, fp16 3,96 TOPS, banda 44,3 GB/s);
- por etapa, em 1024 MB: int4 9,3 GB (a compilação sozinha ~8× os pesos), banda 5,2 GB.

## No código
- `hw_ai_probe/ai.py` (`MEASURE_RAM_PER_MB`, `bandwidth_sizes`)
- `hw_ai_probe/inventory/backends/openvino.py` (`measure`)
- `hw_ai_probe/inventory/backends/_measure_openvino.py` (`INT4_BLOCKS`, `_int4_data`, `_bandwidth`)
- `tests/unit/test_ai.py` e `tests/unit/test_measure_openvino.py`
