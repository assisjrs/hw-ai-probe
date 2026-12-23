# ADR-0027: O limite da memória da placa é onde a leitura cai, não onde a alocação falha

Data: 2026-12-23

## Status
Aceito

## Contexto
A memória declarada não é a que um programa consegue usar: o sistema, a tela e outros programas ficam com uma parte. No Windows, o
driver ainda aceita alocar além da placa e move uma parte para a RAM, sem erro nenhum: o programa só fica muito mais lento.

## Decisão
- `run benchmark vram` guarda blocos na placa, um a um, e a cada passo lê tudo o que guardou. A soma confere cada bloco, e a banda da
  leitura mostra se tudo continua na placa.
- O limite (`usable_memory_mb`) é o último passo lido em velocidade plena. O seguinte acabou porque a leitura caiu para menos da metade
  (`spill`), a placa recusou o bloco (`refused`) ou tudo o que ela declara foi usado (`size`).
- Uma leitura lenta só vale se repetir em três tentativas, porque outro programa pode ter usado a placa naquele instante.
- A medida para no primeiro sinal de transbordo, para não empurrar mais nada para a RAM.
- Chip que usa a RAM do sistema (CPU, GPU integrada, NPU) não tem esse limite: pedido pelo nome, dá erro que aponta o
  `run benchmark memory`.

## Alternativas
- Alocar até o erro: no Windows passa muito da placa e responde um número que não serve.
- Ler a memória livre do driver: diz o que está livre, não o que dá para usar em velocidade plena.

## Consequências
- Só mede placas com PyTorch e CUDA por enquanto; outra placa dedicada sai com `problem`.
- Enche a placa: deve rodar com ela livre.

## No código
- `hw_ai_probe/vram.py` (`SPILL_SHARE`), `hw_ai_probe/inventory/backends/_vram_cuda.py`
- `tests/unit/test_vram.py`
