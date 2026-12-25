# ADR-0038: O commit livre é conferido antes de encher a placa

Data: 2026-12-25

## Status
Aceito

## Contexto
O `run benchmark vram` enche a placa (ADR-0027). No Windows, o que um programa guarda na placa também conta no commit, a memória que
o sistema promete aos programas (ADR-0033). Com pouco commit livre, a medida podia fazer outros programas falharem.

## Decisão
- Antes de encher cada placa, `vram.measure` lê o commit livre e só começa se couberem o tamanho declarado da placa, o que o
  runtime toma além dela (`RUNTIME_COMMIT_MB`) e a folga para os outros programas (`ai.MEMORY_HEADROOM_MB`).
- Se não couber, a placa sai sem medida, com o que é preciso e o que está livre em `problem`, e o que fazer em `hint`.
- Só o commit conta, não a RAM livre. Onde o sistema não tem esse limite (`null`), a medida segue como antes.

## Alternativas
- Usar `usage.free_for_programs_mb()`, que inclui a RAM livre: recusaria, no Linux, uma placa maior que a RAM, que ali não a consome.
- Encher só o que couber no commit: não responde quanto a placa entrega, e o número pareceria um limite dela.
- Conferir a cada bloco: o script roda no Python do runtime, sem a lib, e a leitura do sistema teria de ser repetida nele.

## Consequências
- Um Windows com pouco commit livre não mede a placa até liberar memória ou aumentar o arquivo de paginação, mesmo que o
  sistema fosse ampliá-lo sozinho.
- O commit pode cair depois da conferência, se outro programa pedir memória durante a medida.
- A medida de IA com CUDA continua sem olhar a RAM nem o commit livres. Para o `vram`, isto substitui a última consequência do
  ADR-0033.
- `RUNTIME_COMMIT_MB` vem de uma placa só, com um runtime só.

## Evidência
Notebook com RTX 4060 de 8188 MB, Windows 11: com 7843 MB em uso na placa durante a medida, o commit livre caiu de 14,6 para 4,6 GB,
cerca de 2 GB além do tamanho da placa.

## No código
- `hw_ai_probe/vram.py` (`RUNTIME_COMMIT_MB`, `commit_needed_mb`, `no_room`), `hw_ai_probe/usage.py` (`commit_available_mb`)
- `tests/unit/test_vram.py`
