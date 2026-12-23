# ADR-0031: O resultado de cada benchmark diz se a tela estava ligada

Data: 2026-12-23

## Status
Aceito

## Contexto
Com a tela apagada por inatividade, o Windows entra em espera moderna e os programas continuam rodando, mas a máquina mede
diferente. Duas medições do mesmo código, com o mesmo clock, consumo e temperatura, pareciam uma mudança de desempenho do código.
O resultado já dizia a fonte e o perfil de energia (ADR-0006 e ADR-0018), mas não isso.

## Decisão
- Todo benchmark traz `screen_state`, lido no começo e no fim: `on`, `off`, `changed` (um estado no começo e outro no fim), `none`
  (nenhuma tela conectada, como num servidor) ou `null` (o sistema não diz).
- Com `off` ou `changed`, a linha de comando avisa no stderr. A medida não é recusada nem corrigida: a lib mede e informa.
- No Windows, o estado vem de `GUID_CONSOLE_DISPLAY_STATE`, que o sistema informa a quem se registra, sem administrador. Tela com
  brilho reduzido conta como ligada.
- No Linux, vem dos conectores que o kernel mostra em `/sys/class/drm` (`status`, `enabled` e `dpms`), com ou sem ambiente gráfico.
  Uma tela acesa basta para `on`. Sem conector para ler (contêiner), ou com uma placa que não lista nenhum (o driver da NVIDIA sem
  modeset), o estado é `null`, nunca um palpite.
- No macOS é sempre `null`, por enquanto.

## Alternativas
- Ler no log do Windows os eventos de entrada e saída da espera moderna: não vale para máquinas sem espera moderna nem para o Linux.
- Ler a tela durante toda a medida: pegaria uma tela que apagou e voltou no meio, com mais uma thread em todos os benchmarks. Fica
  para quando fizer falta.
- Recusar a medida com a tela apagada: impediria medir servidores e execuções longas sem ninguém por perto.

## Consequências
Quem compara medidas passa a olhar `screen_state` junto com `power_source` e `power_profile`. O campo entra na versão 3 do contrato,
ainda não publicada.

## Evidência
Notebook com RTX 4060 Laptop e Arc, Windows 11, na tomada:

| Medida | Tela ligada | Espera moderna |
|---|---|---|
| Duas cópias na RTX, soma | 20,7 a 21,7 TOPS (24 leituras) | 17,7 a 18,4 TOPS (20 leituras) |
| Uso da Arc com carga total | 98 a 100% | 0% |

A causa dentro do Windows não foi encontrada. O efeito da tela apagada no Linux não foi medido: lá, o campo só registra o estado.

## No código
`hw_ai_probe/screen.py`; `_measured` em `hw_ai_probe/commands.py` (o aviso); `tests/unit/test_screen.py` e
`tests/integration/test_screen_real.py`.
