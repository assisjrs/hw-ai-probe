# ADR-0023: A telemetria própria dos runtimes de IA sai desligada

Data: 2026-12-14

## Status
Aceito

## Contexto
O ADR-0003 garante que a lib não usa a rede, e uma guarda confere que nenhum módulo importa algo de rede. Mas a lib roda os
runtimes de IA que o usuário instalou, e alguns têm telemetria própria. O OpenVINO 2026.5 manda um evento de uso a um servidor de
análise (`www.google-analytics.com:443`) assim que é importado: `import openvino` carrega o conversor de modelos, que inicia a
telemetria. Bastava sondar o OpenVINO (`get devices`, `get usage`, `get capability`) ou medir com ele (`run benchmark ai`) para o
processo tentar sair para a internet, num Linux e num Windows 10. As builds do ONNX Runtime para Windows também registram eventos
de telemetria próprios.

## Decisão
Todo Python de runtime que a lib executa (sondas, consultas e medidas) roda com a telemetria daquele runtime desligada pelo
mecanismo oficial de cada um:

- cada plugin declara em `QUIET_ENV` as variáveis de ambiente de opt-out do seu runtime (OpenVINO: `OPENVINO_TELEMETRY_OPTOUT=1`);
- o núcleo junta as variáveis de todos os plugins e as passa a cada processo que roda, sem trocar as que o ambiente já define
  (quem escolheu outro valor fica com ele);
- quando o runtime é importado no próprio processo da lib, as variáveis entram em `os.environ` antes da importação, também só
  se ainda não existirem;
- um runtime sem variável e com uma função de opt-out a chama no script da medida antes de usar o runtime (ONNX Runtime:
  `disable_telemetry_events()`, antes de cada sessão). A sonda do inventário só pede ao ONNX Runtime a lista de provedores,
  sem criar sessão.

O README e o SECURITY.md dizem que os runtimes podem ter telemetria própria e como a lib a desliga.

## Alternativas
- **Só documentar:** deixaria quem segue a promessa de "100% offline" com um processo que tenta sair para a internet.
- **Gravar o opt-out na configuração do runtime** (`opt_in_out --opt_out`, que escreve um arquivo de consentimento na pasta do
  usuário): muda o estado da máquina fora dos caminhos que o usuário deu à lib, e vale para todos os outros programas dele.
- **Bloquear a rede do processo filho:** não há meio portável na biblioteca padrão, e o opt-out oficial já resolve.

## Consequências
- Nenhuma sonda nem medida faz o OpenVINO tentar sair para a internet.
- Um plugin de um runtime novo com telemetria declara o seu `QUIET_ENV` (ou chama a função de opt-out no seu script).
- Um programa que importa a lib e o OpenVINO no mesmo processo fica com a telemetria do OpenVINO desligada, a não ser que já tenha
  definido a variável.

## Evidência
No Windows 10 com OpenVINO 2026.5.1, um `import openvino` com toda conexão registrada e recusada: sem a variável, tentou
resolver `www.google-analytics.com` e conectar à porta 443; com `OPENVINO_TELEMETRY_OPTOUT=1`, nenhuma tentativa. Num Linux com o
mesmo OpenVINO, `run benchmark ai` tentou 3 conexões numa rodada, e `get usage` também tentou.

## No código
`hw_ai_probe/inventory/backends/openvino.py` (`QUIET_ENV`), `hw_ai_probe/inventory/common.py` (`quiet_env`, `_default_run_cmd`,
`_default_import`), `hw_ai_probe/inventory/backends/_measure_directml.py` (`_session`). Testes em `tests/unit/test_inv_common.py`
e `tests/unit/test_measure_directml.py`.
