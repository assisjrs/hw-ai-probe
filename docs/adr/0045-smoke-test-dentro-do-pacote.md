# ADR-0045: O smoke test vai no pacote e serve em qualquer máquina

Data: 2026-12-28

## Status
Aceito

## Contexto
O ADR-0032 deixou o smoke test no repositório: quem só fez `pip install` precisava descobrir o endereço do arquivo e baixá-lo. Quem instala
pode querer saber se a biblioteca funciona na própria máquina, com os chips que tiver. O teste também usava a rede sem ninguém pedir (baixava o pacote do índice
para comparar), deixava na pasta temporária do sistema o que um programa interrompido não apagasse, e reprovava três máquinas sãs: a GPU
integrada com a tela apagada, para a qual o Windows dá 0%, a placa virtual ou dividida, que não informa o uso, e a máquina em que
uma conferência falhava com um trabalho ainda rodando no chip.

Este ADR substitui o ADR-0032 no lugar do teste, no comando e na comparação com o índice. O resto do que ele decidiu continua valendo.

## Decisão
- O teste vai no pacote, em `hw_ai_probe/smoke.py`, e roda com `hw-ai-probe run smoke-test`. `--heavy` mede cada chip, com os runtimes da
  configuração da pessoa, lida de uma cópia. O código de saída é 1 quando algo falha. A saída entra no contrato.
- Continua de caixa preta: cada conferência roda a biblioteca instalada em outro processo. O arquivo não importa nada dela e funciona sozinho
  (`python smoke.py --python <python>`), para um pacote tão quebrado que nem abre o comando, ou uma versão antiga.
- Serve em qualquer máquina: descobre os chips na hora, não cita marca nem caminho, passa só com CPU, no Windows e no Linux, e o que a
  máquina não tem é `SKIP` com o motivo.
- Não usa a rede. A comparação com o índice, que só interessa à publicação, fica em `tests/smoke/published.py`, fora do pacote.
- Tudo o que ele e os programas que chama gravam fica numa pasta só, removida no fim. Se algo ainda a segura, o `hint` diz qual é.

## Alternativas
- Só `python -m hw_ai_probe.smoke`: quem instalou com pipx ou uv não tem esse Python à mão, e o comando não apareceria em `api-resources`.
- Comparar com o índice quando pedido, dentro do pacote: a biblioteca nunca usa a rede, e um teste garante isso.
- Uma cópia em `tests/smoke/` igual à do pacote: duas fontes. Ficou um aviso com o endereço novo, porque a página das versões até a 0.7.0
  no PyPI aponta para lá.

## Consequências
Uma conferência nova não pode supor um chip, uma marca nem o estado da tela. Quem quiser saber se os arquivos são os publicados compara a
`fingerprint` com a de outra máquina ou roda `published.py`.

## No código
`hw_ai_probe/smoke.py`; `register_smoke` em `hw_ai_probe/commands.py`; `failed` em `hw_ai_probe/console.py`; `tests/smoke/published.py`;
`tests/unit/test_smoke_script.py`, `test_console_smoke.py` e `test_published_script.py`; as guardas `test_no_network.py` e
`test_core_without_brand.py`, que agora também valem para o teste.
