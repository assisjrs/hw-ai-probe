# ADR-0040: Cada processo diz a sua placa, pelo uuid e pelo índice do runtime

Data: 2026-12-27

## Status
Aceito

## Contexto
`gpu_usage.read_now()` listava os processos de todas as placas NVIDIA sem dizer em qual cada um estava. Com duas placas, quem usa a
biblioteca não sabia qual delas um processo ocupa. O `nvidia-smi` lista os processos com o uuid da placa, mas não com o índice. O
inventário guarda o índice do CUDA em `backends`, e o seu `gpu.0` é a placa com mais memória, que pode não ser a de índice 0.

## Decisão
- O plugin pede `gpu_uuid` na lista de processos e `index,uuid` na lista de placas, e liga um ao outro. Continuam sendo duas chamadas.
- Cada processo ganha `backend` e `index`, os mesmos nomes de `read_devices()`, e `device`, o id do inventário.
- `device` só tem valor quando quem chama dá o inventário: `read_now(inventory)`. Uma placa que não se encontra fica `None`.
- Um processo em duas placas aparece uma vez em cada uma, com a memória que tem ali.
- `memory_used_mb`, `memory_mb` e `utilization_pct` do total continuam sendo os da primeira placa, como antes.

## Alternativas
- Coletar o inventário dentro de `read_now()`: a leitura de agora, feita em laço, passaria a rodar todos os plugins.
- Dar só o índice: quem usa teria de repetir a ligação com o inventário, e trocar o índice por `gpu.N` é um erro fácil.
- Uma chamada ao `nvidia-smi` por placa (`-i`): o número de chamadas cresceria com o de placas.
- Ligar pelo endereço PCI: serve igual, mas o uuid não muda de formato entre as duas listas.

## Consequências
- Vale para as placas NVIDIA. Um plugin de outra marca que saiba ler processos só precisa dar `backend` e `index`.
- Quem precisa da memória e do uso de cada placa usa `read_devices()`.

## Evidência
A ajuda do próprio `nvidia-smi` lista `gpu_uuid` entre os campos dos processos nas versões 390.48 e 580.95.05. O caso de duas placas
foi provado só com dados simulados.

## No código
`hw_ai_probe/inventory/backends/cuda.py` (`usage_data`), `hw_ai_probe/gpu_usage.py` (`read_now`), `hw_ai_probe/contract.json` (versão 5);
`tests/unit/test_gpu_usage.py`.
