# ADR-0004: Dispositivos por tipo e número, sem marca

Data: 2026-12-11

## Status
Aceito

## Contexto
Quem usa a lib precisa endereçar dispositivos de forma estável e igual em qualquer máquina, sem escrever regras do tipo "se
for desta marca". Os nomes comerciais mudam, as máquinas misturam fabricantes, e um dispositivo desconhecido não pode sumir só
porque a lib não o reconhece.

## Decisão
- Cada dispositivo é `tipo.número`: `cpu.0`, `gpu.0`, `gpu.1`, `npu.0`.
- Entre as GPUs, `gpu.0` é a de mais memória dedicada; placas iguais desempatam pela ordem do barramento PCI, que é estável.
- Nenhuma palavra de marca no núcleo; marcas só nos plugins de runtime.
- Um dispositivo não reconhecido aparece com `identified: false` e os dados crus do sistema, nunca é descartado. A identidade
  vem do sistema operacional.

## Alternativas
- Ordem em que o sistema lista os adaptadores: muda entre drivers e reinicializações.
- Nomes com marca (`nvidia.0`): acopla quem usa a lib ao fabricante.

## Consequências
- `gpu.0` é a placa mais forte em memória, o que simplifica quem procura "a placa principal".
- Duas placas iguais mantêm os mesmos ids entre execuções.

## No código
- `hw_ai_probe/inventario/comum.py` (`atribuir_ids`)
- `testes/guardas/test_nucleo_sem_marca.py`, `testes/unidade/test_inv_comum.py`
