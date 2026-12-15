# ADR-0002: Núcleo sem dependências e runtimes de IA em processo isolado

Data: 2026-12-10

## Status
Aceito

## Contexto
Os runtimes de IA (PyTorch com CUDA, OpenVINO, ONNX Runtime…) são grandes, mudam de versão com frequência e costumam morar em
ambientes Python separados. Um inventário que importa todos eles não instala em máquina nenhuma, e um que importa só alguns não
enxerga os outros. Rodar código de outro ambiente também tem risco: a pasta do script entra no caminho de importação e pode
sombrear pacotes (um arquivo com o nome do runtime ao lado do script quebra o `import`).

## Decisão
O núcleo usa só a biblioteca padrão do Python. Cada runtime é um plugin descoberto na hora; quando a medida precisa do runtime,
o plugin roda um script no Python que tem esse runtime (configurável por backend), sempre com `-I` (modo isolado: sem a pasta
do script nem variáveis do usuário no caminho). Um runtime ausente faz o plugin sumir sem erro.

## Alternativas
- Dependências opcionais (`pip install hw-ai-probe[cuda]`): obrigaria todos os runtimes no mesmo ambiente.
- Importar o runtime no processo da lib: um runtime quebrado derrubaria o inventário inteiro.

## Consequências
- `pip install` da lib não baixa nada pesado; o inventário funciona em qualquer máquina.
- As medidas de IA custam a partida de um processo por runtime (alguns segundos).
- Toda sonda nova em outro Python tem de usar `-I` (há guarda para isso).

## Evidência
Sem `-I`, a primeira medida pelo OpenVINO falhou: a pasta dos plugins sombreava o pacote `openvino`.

## No código
- `hw_ai_probe/inventory/backends/` (um plugin por runtime; `_measure_*.py` são os scripts que rodam no outro Python)
- `hw_ai_probe/inventory/common.py` (`python_for`, a sonda com `-I`)
- `tests/unit/test_inv_backends.py` (`test_every_probe_in_another_python_runs_isolated`: as sondas e os scripts de medida usam `-I`)
