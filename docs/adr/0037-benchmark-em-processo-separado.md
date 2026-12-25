# ADR-0037: Um benchmark pode rodar em um processo separado, com tempo-limite

Data: 2026-12-25

## Status
Aceito

## Contexto
As funções Python que medem (`ai.measure`, `vram.measure`…) rodam no processo de quem chama. Os trabalhos de cada chip já têm processo e prazo
próprios (ADR-0020), mas o inventário, as leituras de uso e a espera pelo fim de um trabalho dependem do driver, e um driver travado prende
quem chamou, sem erro e sem fim. Um programa que fica no ar por dias não pode depender disso. A saída era montar a linha de comando, vigiar
o processo, encerrar a árvore e interpretar o JSON e os avisos, tudo de novo em cada programa.

## Decisão
- `benchmark_process.run(benchmark, devices, options, ...)` roda o comando `run benchmark` em um processo filho e devolve o dicionário do
  `-o json`. Os nomes, as opções, as conferências e os erros de uso são os do comando, porque é o próprio comando que os aplica, antes de medir.
- Há sempre um tempo-limite (`DEFAULT_TIMEOUT_S`, 30 minutos, para o benchmark inteiro). Passado ele, o filho e os descendentes são encerrados
  por PID, também os que têm sessão própria, como o programa do `run benchmark custom`.
- Quem vigia é `sentinel.watch_process`: com `log`, a execução entra no log como qualquer outra. Sem `log`, nada fica no disco.
- Um processo preso no driver pode não morrer nem quando o sistema manda. A espera pelo fim dele também tem limite (`END_WAIT_S`), e o erro
  diz que ele continua rodando, com o PID, em vez de dizer que foi encerrado.
- Um processo encerrado à força não apaga os seus arquivos temporários. Os que o benchmark cria na pasta de `--folder` têm no nome o PID do
  processo que os criou, e quem o encerrou apaga só esses.
- Um PID só é encerrado se ainda for do processo que a biblioteca abriu, pela hora de nascimento dele. No Linux e no macOS, o processo é
  parado antes da leitura da árvore, para não abrir mais um filho no meio.
- Erro de uso, falha do filho e tempo esgotado viram `Error`, com `hint`. Os avisos do comando (bateria, tela apagada, fonte do inventário que
  falhou) chegam a `warn` como `{source, problem, hint}`; sem `warn`, saem no stderr, como no comando.
- O filho usa a mesma cópia da biblioteca que quem chamou e não importa nada da pasta em que roda.

Para isso o sentinel mudou em quatro pontos, que valem para todo `watch_process`: a espera depois do tempo-limite tem fim; o tempo-limite
vale também quando o comando acabou e um filho dele ainda segura a saída; uma exceção em quem vigia (Ctrl+C) encerra o comando; e um comando que não
abre fica no log como erro.

## Alternativas
- `multiprocessing`: no Windows ele reimporta o programa de quem chama, e não encerra os netos.
- As opções como parâmetros de cada função `measure`: seriam uma segunda porta, com outros nomes e outra conferência.
- Conferir as opções também no processo de quem chama, para o erro sair sem abrir o filho: a regra ficaria em dois lugares, e conferir um
  dispositivo exige o inventário, que é uma das partes que podem travar.
- Um comando no console: quem usa o console já está em outro processo.
- Um tipo de erro para o tempo esgotado: quem precisa da classe do erro passa `log` e lê `error_class`.

## Consequências
- Um erro de uso custa abrir um Python, e um erro que depende do dispositivo custa também um inventário.
- Um benchmark quase não escreve enquanto mede: `heartbeat_max_s` o daria por parado; o que serve é `expected_s`.
- Se quem chama for morto pelo sistema, sem exceção, o benchmark segue até o fim dele.
- No Linux, se o filho morrer sozinho, o que ele abriu em outra sessão deixa de ser alcançado.

## No código
`hw_ai_probe/benchmark_process.py` (`run`, `main`), `hw_ai_probe/sentinel.py` (`watch_process`, `END_WAIT_S`), `hw_ai_probe/processes.py`
(`end_tree`, `is_zombie`), `hw_ai_probe/commands.py` (`warning_line`, `read_warning`), `hw_ai_probe/benchmarks.py` (`scratch_prefix`, `remove_scratch`); `tests/unit/test_benchmark_process.py`,
`tests/unit/test_sentinel.py` e `tests/integration/test_benchmark_process_real.py`.
