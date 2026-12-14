# ADR-0020: Um teste lento é medido por uma execução, e a medida tem prazo

Data: 2026-12-14

## Status
Aceito

## Contexto
A GeForce 930M medida pelo OpenVINO (o plugin de GPU dele é feito para outras placas) fez cerca de 3,4 GFLOPS, uns 150× menos que a
mesma placa pelo CUDA. Uma inferência da matmul 4096 levou 40 s. As janelas de tempo do ADR-0006 rodam uma rodada de aquecimento e
pelo menos uma rodada por janela, de 4 requisições cada: o primeiro teste levou 643 s, e a medida inteira passaria de uma hora. O
plugin mata o script no seu timeout (900 s no OpenVINO), e tudo o que já tinha sido medido se perdia: o resultado só dizia "gave no
answer".

## Decisão
- Quando a execução que confere o teste já leva mais que `SLOW_RUN_FACTOR` (5) vezes o tempo do teste inteiro (`--seconds`), essa
  execução é a medida: a vazão é 1 / tempo dela, a latência é o próprio tempo, sem janelas e sem a segunda compilação da latência. O
  check diz "one run took … timed by that run". Uma execução só um pouco acima do tempo do teste continua nas janelas.
- O plugin dá ao script um prazo (`MEASURE_LIMIT_SHARE`, 75% do timeout do plugin, contado desde o início do processo). Passado o
  prazo, nenhum teste começa; cada um que ficou de fora diz isso no check, e a resposta vem com o que foi medido.
- Vale para todos os scripts de medida (guarda em `tests/guards/test_measure_scripts.py`).

## Alternativas
- Só aumentar o timeout: a medida da 930M passaria de uma hora, ocupando a placa sem necessidade.
- Pular o chip lento: some uma informação verdadeira (o runtime é lento naquele chip), que o usuário precisa para escolher o runtime.
- Uma janela única curta: ainda roda pelo menos uma rodada inteira de requisições; num chip de 40 s por execução, minutos por teste.
- Medir por uma execução sempre que ela passa do tempo do teste (fator 1): na CPU, a matmul 4096 leva 2 s por execução, e com
  `--seconds 0.5` deu 0,07 TOPS por uma execução contra 0,12 nas janelas. Sozinha, uma execução de um modelo compilado para vazão
  usa só parte dos núcleos (um stream).

## Consequências
- Num chip lento, a vazão vem de uma execução só, sem a mediana das janelas: menos precisa, mas da ordem certa e conferida. Num chip
  com vários streams (a CPU), uma execução sozinha subestima a vazão; o fator 5 deixa esse caso para chips realmente lentos.
- A primeira execução inclui algum custo de início; num chip em que ela passa do tempo do teste, esse custo é pequeno perto dela.
- O teste em andamento quando o prazo passa ainda termina; o prazo deixa 25% do timeout para ele e para a resposta.

## Evidência
- GeForce 930M, OpenVINO, matmul 4096 em fp16: 40 s por inferência, 643 s nas janelas de um teste; a mesma placa pelo CUDA: 0,5
  TFLOPS. Com a regra, a medida inteira levou 120 s, conferida.
- i7-6500U, OpenVINO, matmul 4096 em fp16: 2 s por execução; por uma execução, 0,07 TOPS; nas janelas (`--seconds 5`), 0,12 TOPS.

## No código
- `hw_ai_probe/inventory/backends/_measure_openvino.py`, `_measure_cuda.py` e `_measure_directml.py` (`_slow`, `_out_of_time`, `DEADLINE`)
- `hw_ai_probe/ai.py` (`MEASURE_LIMIT_SHARE`, `measure_limit_s`); os plugins `openvino.py`, `cuda.py` e `directml.py` passam o prazo
- `tests/unit/test_measure_openvino.py`, `tests/unit/test_measure_directml.py`, `tests/unit/test_ai.py`, `tests/guards/test_measure_scripts.py`
