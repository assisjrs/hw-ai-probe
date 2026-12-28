# ADR-0044: Vulkan, OpenVINO e ROCm também ligam placas iguais pelo endereço PCI

Data: 2026-12-28

## Status
Aceito

## Contexto
O ADR-0043 liga o índice do CUDA e do DirectML à placa pelo endereço PCI. Vulkan, OpenVINO e ROCm ficaram pela ordem, porque o endereço
não está nas listas que a biblioteca lia. Os três o informam em outro lugar:
- ROCm: `rocm-smi --showbus`, na mesma chamada;
- OpenVINO: a propriedade `DEVICE_PCI_INFO`, que só as versões recentes respondem para GPUs;
- Vulkan: a listagem completa do `vulkaninfo`, quando o driver tem a extensão `VK_EXT_pci_bus_info`. O `--summary` não traz.

## Decisão
- Os três passam a dizer o endereço, e vale para eles a regra do ADR-0043.
- A listagem completa do Vulkan só é pedida quando o resumo tem duas placas do mesmo modelo.
- Sem o endereço, o que identifica a placa no runtime (`index`, ou `device` no OpenVINO) só some quando o inventário tem outra placa igual.
  Isso vale para qualquer plugin, sem ele precisar avisar. Placas diferentes ficam como estavam.
- A medição do Vulkan continua achando a placa pela ordem entre as do mesmo modelo, porque o wgpu não informa o endereço. Se ele vê outro
  número delas que o `vulkaninfo`, não mede.

## Alternativas
- O LUID do OpenVINO e do Vulkan: só existe no Windows. O endereço serve nos dois sistemas.
- O UUID do Vulkan: o inventário não tem com o que comparar.
- Pedir sempre a listagem completa: mais lenta, sem ganho em quem não tem placas iguais.

## Consequências
- Com um OpenVINO antigo, duas placas iguais ficam sem `device` e o benchmark pede para atualizar o runtime.
- No Windows, a listagem completa roda pelo `cmd`: sozinho no console, o `vulkaninfo` não termina depois dela.
- O contrato não muda: `index` e `device` já podiam faltar.

## Evidência
Os formatos foram lidos no código-fonte do Vulkan-Tools, do OpenVINO, do wgpu e do `rocm-smi`. A troca e a correção só foram vistas com
dados simulados, sem conferir em uma máquina com duas placas iguais.

## No código
`hw_ai_probe/inventory/common.py` (`_add_finding`, `_has_twin`, `OF_ONE_CARD`), `vulkan.py`, `openvino.py`, `rocm.py` e
`_measure_vulkan.py` em `hw_ai_probe/inventory/backends/`; `tests/unit/test_identical_cards.py`, `tests/unit/test_measure_vulkan.py`.
