# ADR-0032: A versão instalada passa por um smoke test, que cresce a cada versão

Data: 2026-12-23

## Status
Substituído por ADR-0045

## Contexto
A suíte roda sobre o código do repositório. Ela não vê o que chega a quem instala: um arquivo que ficou fora do pacote, um comando que
não foi criado ou uma versão errada no índice. Também não há como alguém com outra máquina conferir a instalação sem clonar o projeto, nem
de saber, a cada versão, se o que já funcionava continua funcionando e se o que entrou funciona.

## Decisão
- `tests/smoke/smoke.py` é um teste rápido de sanidade (*smoke test*), num arquivo só e com a biblioteca padrão. É de caixa preta: roda os
  comandos e a API pública da lib instalada, a partir de uma pasta temporária e com uma configuração própria.
- Cada conferência pertence à versão que trouxe o que ela confere (`@promise`) e roda nela e em todas as seguintes. As antigas pegam
  regressão; cada versão nova acrescenta as suas. Uma versão sem nada visível de fora fica em `NOTHING_TO_SEE`, com o motivo.
- O que a máquina não pode mostrar (sem GPU, sem runtime) é `SKIP`, nunca `FAIL`. As medidas de cada chip só rodam com `--heavy`.
- O resumo diz a versão, se os arquivos instalados conferem com o sha256 do pacote e uma impressão digital, igual em todo computador e
  sistema com o mesmo pacote. Ela só conta os arquivos da lib, porque o instalador grava outros, diferentes em cada máquina.
- O pacote conferir com a própria lista não basta: um construído da `main` pode ter o mesmo número de versão e outro conteúdo. Por isso o
  teste baixa o pacote daquela versão do índice e diz `same`, `different` ou `not checked` (sem rede, versão não publicada). Só é falha
  quando pedido com `--published`.
- O resumo não traz nome de pessoa, de computador nem pasta pessoal.
- Toda versão passa pelo TestPyPI antes do PyPI, com o mesmo número e os mesmos arquivos: o `publish.yml` envia, instala de lá em Windows e
  Linux, roda o teste e só então envia ao PyPI, onde repete a instalação e o teste. O pip só aceita o arquivo construído naquela execução.
  O mesmo teste roda em cada PR sobre o pacote construído.
- Publicar não espera o macOS, que não tem suporte oficial: um job cancelado na fila conta como falha da suíte e impediria o envio. Antes da
  versão final, o macOS tem até três tentativas no commit que será publicado (a regra está no AGENTS.md).

## Alternativas
- Um comando da própria lib (`hw-ai-probe self-test`): testaria a lib com ela mesma, e um pacote quebrado poderia nem abrir o teste.
- pytest: exigiria instalar mais um pacote e clonar o repositório ou baixar vários arquivos.
- Comparar cada versão com a anterior, reprovando qualquer diferença: toda mudança proposital reprovaria. `--baseline` lista as diferenças
  para leitura ao lado do CHANGELOG, sem reprovar.

## Consequências
A release passa a pedir as conferências da versão nova. O teste não cobre tudo: cobre o que se vê de fora e é barato conferir. Um
número de versão não se reutiliza nem no TestPyPI: se o defeito aparecer lá com o número final, a correção sai com outro número. Por isso o
ensaio com `rc` continua valendo a pena.

## Evidência
Num Linux sem GPU, a versão 0.5.0 passa, e as versões 0.3.1 e 0.4.0 publicadas passam nas suas promessas. Cobradas pela versão seguinte
(`--expect`), a 0.3.1 falha nas três conferências da 0.4.0, e a 0.4.0 falha nas quatro da 0.5.0: o teste enxerga a falta do que promete.

## No código
`tests/smoke/smoke.py`; `tests/guards/test_smoke.py` (toda versão do CHANGELOG tem conferência); `tests/unit/test_smoke_script.py`;
os jobs `package` de `.github/workflows/tests.yml` e os `smoke_*` de `.github/workflows/publish.yml`, que chamam
`.github/workflows/smoke.yml`; `tests/guards/test_ci.py` (a ordem da publicação).
