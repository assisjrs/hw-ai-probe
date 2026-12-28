# ADR-0043: O índice de cada runtime vai para a placa de mesmo endereço PCI

Data: 2026-12-27

## Status
Aceito

## Contexto
O inventário liga cada placa ao índice que ela tem em cada runtime. Entre placas do mesmo modelo, a ligação seguia a ordem das listas, e
no Windows a lista do sistema, a do `nvidia-smi` e a do DXGI podem ter ordens diferentes. `gpu.0` podia receber o índice de `gpu.1`:
o benchmark de uma placa rodava na outra, e a placa de cada processo (ADR-0040) saía trocada.

## Decisão
- O CUDA e o DirectML dizem o endereço PCI de cada placa que acham, e o índice vai para a placa de mesmo endereço.
- Sem o endereço, vale o modelo ou o nome, quando só uma placa serve. Se mais de uma serve, o runtime aparece sem `index`.
- Um benchmark não roda por um runtime sem índice: a linha diz o problema e o que fazer.

## Alternativas
- Manter a ordem e avisar: o número errado continuaria saindo com cara de certo.
- Tirar o runtime da placa: esconderia que ela roda CUDA, e a dica mandaria instalar o que já existe.

## Consequências
- Vulkan, OpenVINO e ROCm não dizem o endereço nas listas que a biblioteca lê: entre placas iguais, seguem a ordem, como antes.
- O contrato não muda: `index` já podia faltar.

## Evidência
Só com dados simulados: com as listas em ordens diferentes, `gpu.0` recebia o índice 1 em vez do 0. Não foi conferido em uma máquina
com duas placas iguais.

## No código
`hw_ai_probe/inventory/common.py` (`pair`, `integrate`), `hw_ai_probe/inventory/windows.py` (`_with_dxgi`),
`hw_ai_probe/inventory/backends/__init__.py` (`unplaced`), `INDEXED` em `cuda.py` e `directml.py`; `tests/unit/test_identical_cards.py`.
