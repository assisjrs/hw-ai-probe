# ADR-0003: A lib não usa a rede

Data: 2026-12-10

## Status
Aceito

## Contexto
Uma lib de inventário roda em máquinas de trabalho, às vezes sem internet, às vezes em ambientes onde tráfego inesperado é
problema. Baixar modelos, consultar bancos de dados de hardware ou mandar telemetria tornaria o comportamento dependente da
rede e da disponibilidade de terceiros.

## Decisão
A lib não importa módulos de rede nem abre conexões. Arquivos de teste e modelos chegam por caminho, de quem chama.

## Alternativas
- Rede opcional por uma flag (`--online`): o comportamento passaria a depender de quem liga a flag, a lib teria de tratar
  falhas, tempo e privacidade da chamada, e a guarda deixaria de poder afirmar que nada sai da máquina.
- Consultar uma base pública de especificações para completar o que o sistema não informa: dependência externa e vazamento do
  inventário da máquina.

## Consequências
- O que o sistema operacional e os drivers não informam fica `null`, com a dica do que fazer.
- Um recurso que precise de rede (por exemplo uma base pública de resultados) fica fora da lib.
- A guarda confere só os imports: não pega um subprocesso que chame uma ferramenta de rede nem um socket aberto por `ctypes`.
  Isso se evita na revisão do código.

## No código
- `tests/guards/test_no_network.py` (`test_no_library_module_imports_network`, `test_the_guard_catches_a_network_import`)
