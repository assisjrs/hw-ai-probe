# ADR-0011: Suporte oficial: Windows primeiro, Linux depois

Data: 2026-12-12

## Status
Substituído por ADR-0019

## Contexto
Cada sistema expõe o hardware por caminhos diferentes (APIs do Windows, `/proc` e `/sys` no Linux, outros no macOS). Testar e
manter todos com o mesmo cuidado não cabe no esforço de um projeto pequeno.

## Decisão
- Suporte oficial: Windows x64 primeiro, Linux depois, Python 3.10 ou mais novo.
- macOS, ARM e outros não têm suporte oficial; o que já funciona continua.
- A suíte roda no CI em Windows e Linux, no Python 3.10 e no 3.13.

## Alternativas
- Suporte igual para todos: o código de cada sistema sem teste de verdade apodrece.

## Consequências
- Um defeito fora do Windows e do Linux é bem-vindo, mas sem garantia de correção.

## No código
- `.github/workflows/tests.yml`
- `tests/guards/test_package.py` (`test_code_and_tests_run_on_the_minimum_python`: sintaxe e módulos do Python mínimo)
