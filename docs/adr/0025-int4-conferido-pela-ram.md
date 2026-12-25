# ADR-0025: O teste int4 também se confere pela RAM que o modelo compilado ocupa

Data: 2026-12-19

## Status
Substituído por ADR-0034

## Contexto
O teste int4 (ADR-0010) só conta quando o modelo compilado mostra os pesos em int4, e conta meio byte por peso na banda. Numa VM
Linux com Xeon Family 6 Model 173 (AMX) e OpenVINO 2026.5 na CPU, o modelo compilado mostrava a constante dos pesos em `i4` e o
teste saía `checked: true`, mas compilar fez o processo crescer cerca de 8× o tamanho dos pesos int4: com 512 MB de pesos, de
0,6 GB para 4,7 GB, e assim ficou depois de liberar o grafo. O runtime guarda os pesos desempacotados em algum lugar que o modelo
compilado não mostra, e a banda a meio byte por peso subestima o que é lido de verdade. O que esse runtime faz por dentro não foi
conferido: a VM não estava disponível quando a correção foi feita.

## Decisão
- Quando o modelo compilado mostra os pesos em int4, o teste também mede quanto a RAM do processo cresceu ao compilar (o resident
  set no Linux, o working set no Windows). Se cresceu mais de `INT4_RAM_FACTOR` (2) vezes o tamanho dos pesos int4, o teste não
  conta, com uma nota que dá os dois números.
- O fator 2 fica entre o que se mede com os pesos em int4 (1,0 a 1,2×) e o menor desempacotamento possível (bf16, 4×).
- A RAM não entra quando o runtime não mostra o formato dos pesos (GPU e NPU): ali `runs_as` já fica `null` com uma nota, e o
  crescimento inclui carregar o plugin da GPU (421 MB com 64 MB de pesos num Arc integrado, onde os pesos ficam comprimidos).
- Sem leitura da RAM (outro sistema), vale só o modelo compilado, como antes.

## Alternativas
- Exigir que a operação de cálculo (`FullyConnected`) rode em `i4`: a precisão dessa operação é a do cálculo, não a dos pesos
  guardados. Um runtime que descomprime os pesos aos poucos durante o cálculo poderia mostrar `bf16` e ainda ler meio byte por
  peso, e o modelo compilado pode esconder a cópia desempacotada. O sintoma medido foi a RAM.
- Contar a banda pelo tamanho desempacotado: não se sabe em que precisão o runtime guardou os pesos, e o número seria um palpite
  (ADR-0013).

## Consequências
- Numa CPU em que o runtime desempacota os pesos, o teste int4 sai "not counted" em vez de uma banda errada; os tetos de tokens/s
  continuam vindo da maior banda conferida.
- A leitura da RAM fica no script de medida do OpenVINO, que roda isolado (`-I`) no Python do runtime e não importa a lib.
- O consumo continua: o fator de RAM da medida (`MEASURE_RAM_PER_MB`, ADR-0014) não muda.

## Evidência
- Core Ultra 7 155H (sem AMX), OpenVINO 2026.5, CPU: compilar cresceu 77 MB para 64 MB de pesos int4 e 262 MB para 256 MB; o
  teste conta (54,4 GB/s de pesos int4).
- i7-4500U, CPU: 270 MB para 256 MB de pesos.
- Xeon Family 6 Model 173 (AMX), CPU: ~4100 MB para 512 MB de pesos.

## No código
- `hw_ai_probe/inventory/backends/_measure_openvino.py` (`_int4`, `_rss_mb`, `INT4_RAM_FACTOR`)
- `tests/unit/test_measure_openvino.py::test_int4_weights_the_runtime_unpacked_in_ram_are_not_counted`
- `tests/integration/test_measure_openvino_real.py::test_the_process_ram_follows_a_real_allocation`
