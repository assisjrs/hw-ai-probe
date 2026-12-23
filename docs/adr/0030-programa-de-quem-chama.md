# ADR-0030: Um benchmark roda o programa de quem chama e confere a resposta

Data: 2026-12-23

## Status
Aceito

## Contexto
O benchmark de IA é sintético (ADR-0006) e a lib não conhece tarefas nem modelos (ADR-0001). Ele diz o teto de um chip, mas não se um
modelo de verdade roda nele, em quanto tempo e com quanta memória. Quem quer essa resposta acaba refazendo por fora o que a lib já
sabe fazer: vigiar o processo, classificar o erro, ler o uso e as temperaturas. Uma medida sem conferência também não serve
(ADR-0013), e a resposta de um modelo muda de uma execução para outra: um texto gerado, uma voz ou uma imagem raramente saem iguais
byte a byte.

## Decisão
- `run benchmark custom` (em Python, `custom.measure`) recebe de quem chama o programa, a entrada e a resposta esperada. A lib roda
  o programa uma vez, mede e confere; nenhum nome de tarefa, modelo ou formato entra no código.
- A resposta esperada é obrigatória e não pode ser vazia. A resposta é o que o programa imprime no stdout ou um arquivo (`--answer`); um
  arquivo que já existia e não foi escrito de novo não vale.
- Quem chama diz como conferir: `text` (padrão, só ignora o espaçamento), `words` (palavras em ordem, sem maiúsculas nem pontuação: 100%
  menos a taxa de erro de palavras) ou `exact` (`sha256`), com a semelhança mínima (`--min-similarity-pct`, 100 se não for dita). Para o
  que esses não servem (imagem, voz), `--checker` roda um programa de quem chama, que compara os dois arquivos e imprime a
  semelhança, de 0 a 100, na última linha.
- O chip é escolhido por quem chama e quem o usa é o programa. Cada runtime dá um nome ao chip, então a lib traduz: `{cuda}` e `{openvino}`
  nos argumentos, e `HW_AI_PROBE_DEVICE` e `HW_AI_PROBE_DEVICE_<BACKEND>` no ambiente. Pedir um runtime que o chip não tem é erro
  antes de rodar.
- O uso de todos os dispositivos é lido durante a execução e sai em `usage`: um chip escolhido que ficou parado mostra que o programa
  rodou em outro lugar (um runtime que cai para a CPU não avisa).
- O programa pode informar quanto durou só o trabalho, sem carregar o modelo, num arquivo cujo caminho recebe em
  `HW_AI_PROBE_WORK_TIME_FILE`. Só ele sabe quando o trabalho começou. A lib não tem como conferir esse número, só que ele cabe no tempo que
  mediu; por isso o campo se chama `reported_work_s`, separado do `run_s`, e não entra no `checked` (ADR-0013). Um valor impossível
  não conta, e `note` diz por quê.
- Chamada errada é erro (nada roda); programa que falha é resultado (`status: error`, com a classe do erro do sentinel). Há sempre um tempo
  limite (`DEFAULT_TIMEOUT_S`), que encerra o programa e os filhos dele.

## Alternativas
- O programa numa opção (`--command "python x.py"`): cada sistema trata aspas de um jeito. O console já tem `--` para um comando.
- Forçar o chip pelo ambiente (`CUDA_VISIBLE_DEVICES`): só vale para um runtime e muda a numeração que o programa vê.
- Conferir imagem e voz na lib: exigiria dependências (ADR-0002) e escolher uma métrica por tipo de tarefa.
- Aceitar execução sem resposta esperada, com `checked` nulo: seria uma medida não conferida.
- Ler o tempo do trabalho no stdout: misturaria com a resposta. Num sinal de "começou" vigiado pela lib: a precisão seria a da vigia.
- Usar `sentinel.watch_process`: ele exige um log em disco e trata a saída linha a linha; aqui a resposta precisa sair inteira. A
  classificação do erro e o encerramento da árvore são os mesmos dele.

## Consequências
- As fichas de cada tarefa (programa, entrada, resposta esperada, semelhança mínima) ficam com quem chama.
- `run_s` inclui carregar o modelo; `reported_work_s` só existe quando o programa o informa.
- O arquivo do tempo fica numa pasta temporária que a lib cria e apaga: nada sobra onde quem chama não pediu.
- `device_memory_mb` é a diferença do chip inteiro: outro programa usando o mesmo chip entra na conta.
- A RAM é lida a cada `MEMORY_EVERY_S`; um pico mais curto só aparece se for de um processo só ainda vivo na leitura seguinte.
- A lib roda um programa que não é dela, com as permissões de quem chamou: a regra de não usar rede (ADR-0003) vale para a lib, não para
  ele.

## No código
`hw_ai_probe/custom.py` (`measure`, `_filled`, `_run`), `hw_ai_probe/compare.py` (`METHODS`, `edit_distance`), `hw_ai_probe/processes.py`
(`tree_memory_mb`), `hw_ai_probe/usage.py` (`sample`), `hw_ai_probe/sentinel.py` (`explain_exit`), `hw_ai_probe/contract.json` (versão 3);
testes em `tests/unit/test_custom.py`, `test_compare.py`, `test_console_custom.py` e `tests/integration/test_custom_real.py`.
