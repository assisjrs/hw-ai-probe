# ADR-0042: No Windows, a leitura de cada placa é ligada pelo endereço PCI

Data: 2026-12-27

## Status
Aceito

## Contexto
No Windows, o `get usage` junta duas fontes: os contadores do sistema, que conhecem a placa pelo LUID (o mesmo do DXGI), e o
`nvidia-smi`, que dá a temperatura, o clock e o uso. A ligação era pelo nome e, entre nomes iguais, pela ordem. O DXGI começa pela placa
do monitor principal e o `nvidia-smi` segue a ordem do PCI: com duas placas do mesmo modelo, uma podia mostrar a leitura da outra. O
empate dos ids também era desfeito pela ordem do DXGI, enquanto o inventário usa a do PCI, e `gpu.0` podia ser uma placa em cada comando.

## Decisão
- O endereço PCI de cada adaptador vem do LUID, pelo núcleo gráfico do Windows (`D3DKMTQueryAdapterInfo`), e o de cada leitura vem do
  `nvidia-smi` (`pci.bus_id`). A leitura vai para a placa de mesmo endereço.
- Sem o endereço, vale o nome, só quando uma única placa e uma única leitura têm aquele nome. Senão, a leitura fica desconhecida.
- O empate dos ids no `get usage` segue o endereço PCI, com a mesma função que o inventário usa (`common.pci_order`).

## Alternativas
- Pôr as placas iguais em ordem de PCI e parear pela ordem: erra quando uma das fontes não lista todas as placas.
- LUID pela API do CUDA: exige iniciar o driver a cada leitura, e só vale para uma marca.
- Desconhecido sempre que houver duas placas iguais: nunca erra, mas esconde uma leitura que o sistema sabe ligar.

## Consequências
- `read_devices()` ganha `pci_slot`. O `get usage` não muda de campos.
- Duas placas iguais sem endereço ficam sem temperatura e sem clock, e o uso é só o dos contadores.

## Evidência
Só com dados simulados: com a ordem trocada, a placa ocupada mostrava a temperatura da parada. O caso de duas placas iguais não foi
conferido em uma máquina real.

## No código
`hw_ai_probe/inventory/adapter_address.py`, `hw_ai_probe/inventory/dxgi.py`, `hw_ai_probe/usage.py` (`_reading_of`, `devices`), `hw_ai_probe/inventory/backends/cuda.py`
(`device_usage`), `hw_ai_probe/inventory/common.py` (`pci_order`); `tests/unit/test_usage.py`, `tests/unit/test_adapter_address.py`.
