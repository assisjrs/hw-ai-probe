# Como contribuir

As regras para mudar o código (para pessoas e para agentes de IA) estão todas no [AGENTS.md](AGENTS.md); leia antes de começar.
Quando algo não estiver lá, pergunte na issue ou no PR em vez de adivinhar.

**Testes.** Na raiz do repositório, `python -m pytest testes -q -p no:cacheprovider` roda tudo, nesta ordem: guardas, unidade e
integração. Todo código novo nasce de um teste que falha primeiro (TDD); leia o resultado antes de abrir o PR.

**Commits.** Mensagens em português, dizendo tecnicamente o que mudou e por quê, depois de ler o resultado dos testes. Uma mudança
por commit e nada de dados pessoais ou segredos nos arquivos: antes do commit, revise a diferença e a mensagem (não há teste para
isso; o AGENTS.md lista o que procurar).

**CHANGELOG.** O que quem usa a lib percebe (recurso, comportamento, campo de saída, correção, remoção) entra em "Não lançado"
do [CHANGELOG.md](CHANGELOG.md), na mesma mudança. Testes, CI e refatorações internas ficam de fora.

**ADR.** Uma decisão de arquitetura vira um ADR novo em `docs/adr/`, a partir de `0000-modelo.md`, com o índice atualizado; um ADR
aceito não é reescrito, um novo o substitui. O código aponta para ele (`ADR-0007`) em vez de contar a história.
