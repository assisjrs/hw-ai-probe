# ADR-0018: Windows e Linux têm o mesmo suporte

Data: 2026-12-14

## Status
Aceito

## Contexto
O ADR-0011 pôs o Windows primeiro e o Linux depois. Na prática, os dois andam juntos: a suíte roda no CI nos dois, cada leitura
nova (uso ao vivo, temperaturas, perfil de energia) é escrita para os dois, e a validação em máquina real com GPU tem sido feita
no Linux. Chamar um deles de principal já não descreve o projeto.

## Decisão
- Windows x64 e Linux x64 têm o mesmo suporte oficial, com Python 3.10 ou mais novo; nenhum é prioritário.
- macOS, ARM e outros continuam sem suporte oficial; o que já funciona continua.
- A suíte roda no CI em Windows e Linux, no Python 3.10 e no 3.13.

## Alternativas
- Manter o Windows primeiro: não bate com o que o projeto faz e testa.
- Pôr o Linux primeiro: troca um desequilíbrio por outro.

## Consequências
- Um recurso novo é feito para os dois sistemas, ou diz onde ainda não existe (ex.: o "modo de energia" do Windows 11, ADR-0017).
- A validação em máquina real precisa cobrir os dois; hoje falta uma rodada do benchmark de IA num Windows com GPU.

## No código
- `.github/workflows/tests.yml`
- `tests/guards/test_package.py` (`test_code_and_tests_run_on_the_minimum_python`)
