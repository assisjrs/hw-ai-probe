# ADR-0032: A versão publicada passa por um teste de caixa preta que acompanha o CHANGELOG

Data: 2026-12-23

## Status
Aceito

## Contexto
A suíte roda sobre o código do repositório. Ela não vê o que chega a quem instala: um arquivo que ficou fora do pacote, um comando que
não foi criado ou uma versão errada no índice. Também não há como alguém com outra máquina conferir a instalação sem clonar o projeto, nem
um lugar que confirme, a cada versão, que as promessas do CHANGELOG valem e continuam valendo.

## Decisão
- `tests/blackbox/blackbox.py` é um teste de sanidade (*smoke test*) de caixa preta, num arquivo só e com a biblioteca padrão. Ele roda os
  comandos e a API pública da lib instalada, a partir de uma pasta temporária e com uma configuração própria.
- Cada conferência pertence à versão cujo CHANGELOG a prometeu (`@promise`) e roda nela e em todas as seguintes. As antigas pegam
  regressão; cada versão nova acrescenta as suas. Uma versão sem nada visível de fora fica em `NOTHING_TO_SEE`, com o motivo.
- O que a máquina não pode mostrar (sem GPU, sem runtime) é `SKIP`, nunca `FAIL`. As medidas de cada chip só rodam com `--heavy`.
- O resumo final não traz nome de pessoa, de computador nem pasta pessoal.
- Depois de publicar no TestPyPI ou no PyPI, o `publish.yml` instala do índice a versão publicada, em Windows e Linux, e roda o teste. O
  mesmo teste roda em cada PR sobre o pacote construído.
- Publicar não espera o macOS, que não tem suporte oficial: um job cancelado na fila conta como falha da suíte e impediria o envio.

## Alternativas
- Um comando da própria lib (`hw-ai-probe self-test`): testaria a lib com ela mesma, e um pacote quebrado poderia nem abrir o teste.
- pytest: exigiria instalar mais um pacote e clonar o repositório ou baixar vários arquivos.
- Comparar cada versão com a anterior, reprovando qualquer diferença: toda mudança proposital reprovaria. `--baseline` lista as diferenças
  para leitura ao lado do CHANGELOG, sem reprovar.

## Consequências
A release passa a pedir as conferências da versão nova. O teste não cobre tudo: cobre o que se vê de fora e é barato conferir. No PyPI ele
roda depois do envio, que não se desfaz; por isso o ensaio no TestPyPI vem antes.

## Evidência
Num Linux sem GPU, a versão 0.5.0 passa, e as versões 0.3.1 e 0.4.0 publicadas passam nas suas promessas. Cobradas pela versão seguinte
(`--expect`), a 0.3.1 falha nas três conferências da 0.4.0, e a 0.4.0 falha nas quatro da 0.5.0: o teste enxerga a falta do que promete.

## No código
`tests/blackbox/blackbox.py`; `tests/guards/test_blackbox.py` (toda versão do CHANGELOG tem conferência); `tests/unit/test_blackbox_script.py`;
os jobs `package` de `.github/workflows/tests.yml` e `smoke` de `.github/workflows/publish.yml`.
