# ADR-0036: O teste int4 tenta o cálculo em fp32 quando em fp16 o runtime desempacota os pesos

Data: 2026-12-25

## Status
Aceito

## Contexto
O ADR-0025 passou a não contar o teste int4 quando o modelo compilado ocupa mais RAM do que pesos em int4 ocupariam. Num Xeon com
AMX isso deixava a CPU sem medida int4, e o que o runtime fazia por dentro não tinha sido conferido. Medido agora num Xeon Family 6
Model 207 (OpenVINO 2026.5, CPU): o que desempacota os pesos não é o AMX, é a precisão de cálculo que o teste pede. Com
`INFERENCE_PRECISION_HINT` em f16, o runtime converte os pesos antes do cálculo (nós `Convert` e `Eltwise` em fp16 no modelo
compilado) e ocupa 8× o tamanho deles, também com o AMX desligado. Em fp32, em bf16 e sem pedir precisão, a operação de cálculo lê os
pesos em `i4` e a RAM cresce 1,0 a 1,2×.

## Decisão
- O teste pede fp16, como antes. Só quando nele o runtime desempacota os pesos, compila de novo pedindo fp32 e mede esse.
- A regra que confere os pesos é a do ADR-0025 e vale para as duas tentativas: o modelo compilado tem de mostrar os pesos em int4 e a
  RAM do processo não pode crescer mais de `INT4_RAM_FACTOR` (2) vezes o tamanho deles. O fator fica entre o que se mede com os pesos
  em int4 (1,0 a 1,2×) e o menor desempacotamento possível (bf16, 4×).
- A RAM das duas tentativas se compara com a de antes da primeira: se a memória da primeira não voltasse, a segunda a reaproveitaria e
  pareceria não ocupar nada.
- Se as duas desempacotam, o teste não conta, com uma nota para cada uma.
- A RAM não entra quando o runtime não mostra o formato dos pesos (GPU e NPU), onde `runs_as` fica `null` com uma nota, nem onde ela
  não pode ser lida (outro sistema): ali vale só o modelo compilado.

## Alternativas
- Manter o ADR-0025 como estava: não dá número errado, mas deixa sem medida int4 uma CPU que roda int4 bem.
- Pedir fp32 sempre, ou não pedir precisão: mudaria o que se mede nos chips em que o fp16 já funciona, sobretudo nas GPUs.
- Tentar bf16 em vez de fp32: também mantém os pesos em int4, mas foi mais lento (27 contra 37 GB/s com 256 MB) e só existe em CPUs
  com essa instrução.

## Consequências
- Uma CPU dessas ganha a medida int4, com `runs_as: int4`; nos outros chips nada muda.
- Onde o fp16 desempacota, o teste compila duas vezes, e o pico de RAM da primeira continua: o fator `MEASURE_RAM_PER_MB` (ADR-0014)
  não muda.
- Em fp32 vale a quantização dinâmica da entrada, que o OpenVINO liga por padrão na CPU: o erro sobe de 0,04% para 0,5%, dentro da
  tolerância de 2%. É dela que vem a velocidade: desligada, com 256 MB, o erro cai para 0,02% e a banda de 37,0 para 9,8 GB/s.

## Evidência
- Xeon Family 6 Model 207 (AMX, AVX-512 FP16), 4 vCPUs, OpenVINO 2026.5.1, CPU, 1024 MB de pesos int4: em fp16, +8223 MB de RAM e
  10,2 GB/s; em fp32, +1053 MB e 39,0 GB/s. Com 256 MB em fp16: +2099 MB com o AMX e +2072 MB sem ele
  (`ONEDNN_MAX_CPU_ISA=AVX512_CORE_FP16`).
- Pelo comando `run benchmark ai`, duas vezes: 34,9 e 35,6 GB/s, erro de 0,53%, conferido.
- Do ADR-0025: num Core Ultra 7 155H (sem AVX-512) compilar em fp16 cresceu 77 MB para 64 MB de pesos e 262 MB para 256 MB; num
  i7-4500U, 270 MB para 256 MB; num Xeon Family 6 Model 173, ~4100 MB para 512 MB.

## No código
- `hw_ai_probe/inventory/backends/_measure_openvino.py` (`_int4`, `_int4_compiled`, `_int4_weights`, `_rss_mb`, `INT4_RAM_FACTOR`)
- `tests/unit/test_measure_openvino.py::test_int4_weights_unpacked_for_fp16_are_measured_in_fp32`
- `tests/unit/test_measure_openvino.py::test_int4_weights_the_runtime_unpacked_in_ram_are_not_counted`
- `tests/integration/test_measure_openvino_real.py::test_the_process_ram_follows_a_real_allocation`
