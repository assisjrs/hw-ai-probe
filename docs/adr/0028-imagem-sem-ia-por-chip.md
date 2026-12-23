# ADR-0028: O trabalho de imagem sem IA conta a ida e a volta do quadro

Data: 2026-12-23

## Status
Aceito

## Contexto
Efeitos de imagem (desfocar, dar nitidez, redimensionar, misturar) são leves perto de um modelo de IA. Neles, levar o quadro até o chip e
trazer de volta pode custar mais que a conta, e o chip mais forte em TOPS pode perder para a CPU.

## Decisão
- `run benchmark image` mede quadros 1080p por segundo em quatro efeitos e nos quatro em sequência. Cada quadro sai da RAM em bytes e
  volta para a RAM em bytes, dentro do tempo. A linha do chip é a da sequência.
- Cada resultado é comparado com a mesma conta na CPU; uma diferença média acima de 1% da escala reprova o efeito.
- Os mesmos efeitos e parâmetros valem em todos os runtimes (um guard confere).
- Um efeito que não compila em 60 s fica de fora, com a razão no `check`, e os outros são medidos: numa NPU o desfoque não terminava
  de compilar, e a medida inteira ficava sem resposta.

## Alternativas
- Medir só a conta, com o quadro já no chip: repetiria o que o `run benchmark ai` já mede.
- Usar os filtros do ffmpeg: cada fabricante tem um conjunto próprio, sem equivalência entre eles.

## Consequências
- Na CPU, o OpenVINO compara os chips pela mesma régua; não é a velocidade de uma biblioteca de imagem específica.
- No OpenVINO, o desfoque passa os canais como lote: a convolução por canal com um núcleo de 49 valores não terminava de compilar na CPU
  (OpenVINO 2026.5).

## No código
- `hw_ai_probe/image.py`, `_image_cuda.py` e `_image_openvino.py` em `hw_ai_probe/inventory/backends/`
- `tests/unit/test_image.py`, `tests/guards/test_measure_scripts.py`
