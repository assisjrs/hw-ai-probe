# ADR-0005: Um contrato para todas as saídas

Data: 2026-12-12

## Status
Aceito

## Contexto
As saídas em JSON são lidas por programas e por agentes de IA. Nomes diferentes para a mesma informação em comandos diferentes,
unidades implícitas e datas em fuso local levam a erro de leitura. Uma mudança de campo que passa despercebida quebra quem lê.

## Decisão
- Um arquivo de contrato (`hw_ai_probe/contrato.json`) descreve cada saída: campos, tipos e o que pode ser `null`.
- Nomes em inglês, `snake_case`, com a unidade no fim (`_mb`, `_gb_s`, `_tops`, `_pct`, `_c`, `_ms`…); contagens terminam em
  `_count`; instantes terminam em `_at`, em ISO 8601 UTC com `Z`; `device` aponta um dispositivo; `problem` e `hint` descrevem
  uma falha.
- O contrato tem versão e impressão digital; mudar o contrato exige subir a versão (há teste que barra a mudança silenciosa).
- Mudou o formato de um arquivo guardado: migra-se o arquivo, em vez de manter leitura dos dois formatos.

## Alternativas
- Esquema implícito no código: as mudanças só aparecem quando algo quebra.
- Compatibilidade com formatos antigos: cada formato antigo vira código que ninguém mais testa.

## Consequências
- Toda saída real e toda saída de teste passam pela validação do contrato.
- Uma versão publicada não muda sem subir o número.

## No código
- `hw_ai_probe/contrato.json`, `hw_ai_probe/contrato.py`
- `testes/guardas/test_contrato.py`, `testes/integracao/test_contrato_real.py`
