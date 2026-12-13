# ADR-0006: Capacidade de IA sintética, conferida e pela precisão real

Data: 2026-12-12

## Status
Aceito

## Contexto
O número que os fabricantes divulgam (TOPS) é teórico e raramente é o que um programa alcança. Medir com modelos reais
dependeria de pesos, licenças e versões (ADR-0001). Uma medida que não confere o resultado pode medir um atalho: um runtime que
devolve lixo rápido, ou que emula int8 em fp16 e parece int8.

## Decisão
- Dois números por chip: o declarado (do runtime, da tabela por arquitetura ou das instruções da CPU) e o medido.
- A medida usa operações que os modelos fazem o tempo todo (multiplicação de matrizes, convolução, atenção), com dados
  sintéticos e sem modelo nenhum.
- Todo teste confere o resultado contra o NumPy; o que não confere não conta.
- Vale a precisão em que a conta roda de fato, lida no modelo compilado: int8 emulado em fp16 ou fp32 não conta como int8.
- Cada chip é medido por todos os runtimes que sabem medi-lo. Fica o resultado inteiramente conferido; um resultado parcial
  (algum teste não conferiu ou não rodou) perde para ele mesmo com score maior; entre os de mesma situação, fica o de maior score.
- A vazão de cada teste é a mediana de três janelas no mesmo tempo total (um pico ou uma queda passageira não decide).

## Alternativas
- Só o declarado: o número teórico pode ficar bem acima do que roda de fato (numa NPU integrada, perto do dobro: ver a evidência).
- Uma janela só: oscilava entre execuções.

## Consequências
- Rodar o benchmark exige o runtime de cada chip e leva minutos.
- O resultado diz em que precisão cada teste rodou (`runs_as`) e por que algo não contou (`check`).

## Evidência
Numa NPU integrada, o declarado foi da ordem de 11 TOPS e o medido em int8 ficou perto de 5. Contra o Geekbench AI, as
proporções entre os chips de uma mesma máquina batem (README, seção da calibração).

O layout e o modo também contam. Numa RTX de notebook, o int8 com a matriz B em ordem de linha dava 21–24 TOPS; com B em ordem
de coluna, o layout que o int8 por Tensor Core espera, 79–82 TOPS, com o mesmo resultado exato. No fp16, acumular em fp32 deu
~23 TOPS e acumular em fp16 deu ~37 TOPS (erro de 0,3–0,5%, dentro da tolerância de 1% da medida pela CUDA): o declarado das placas de consumo
supõe acumulação em fp16. A medida usa o layout esperado e mede o fp16 nos dois modos, cada um conferido; o fp16 do chip (e o
score) é o da acumulação em fp32, o padrão dos frameworks, comparável entre placas e ferramentas; o modo em fp16 aparece nos testes,
fora do número do chip, como o int4.

A conferência também pode errar: na NPU, a soma de 65.536 elementos da atenção num passo só dava infinito, embora a
atenção conferisse (erro de 0,06%); somando um eixo por vez, ela passa (0,97 TOPS). E a fonte de energia vai junto da medida
(`power_source`): na bateria, um notebook mede 30–60% menos.

## No código
- `hw_ai_probe/ia.py` (`declarada`, `medir`, `_medir_todos`, `score_chip`; a escolha é o `max` por `(checked, score)` em `medir`)
- `testes/unidade/test_ia.py::test_o_runtime_todo_conferido_ganha_do_parcial_de_score_maior`
- `hw_ai_probe/inventario/backends/_medir_openvino.py`, `_medir_cuda.py` (`_execucao`, `JANELAS`, `_mediana`)
- `testes/unidade/test_ia.py`, `testes/unidade/test_medir_openvino.py`
