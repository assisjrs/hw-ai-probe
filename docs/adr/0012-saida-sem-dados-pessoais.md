# ADR-0012: A saída não mostra a pasta do usuário nem os nomes de usuário e de máquina

Data: 2026-12-11

## Status
Aceito

## Contexto
O inventário e as mensagens de erro citam caminhos, nomes de dispositivos e textos do sistema operacional, que podem trazer a
pasta do usuário (`C:\Users\fulano\...`), o nome do usuário ou o nome do computador. Quem cola uma saída num relatório de
defeito, num log compartilhado ou numa conversa vazaria esses dados sem perceber.

## Decisão
- Toda saída passa por um sanitizador (`sanitizar`) antes de sair: a pasta do usuário vira `~`, o nome do usuário vira `<user>`
  e o nome do computador vira `<host>`.
- A troca vale para todo texto, em qualquer nível de dicionários e listas, e ignora maiúsculas e minúsculas; a pasta é
  trocada com barras invertidas ou normais.
- Nomes com menos de 3 caracteres não são trocados como palavra, e a troca só pega a palavra inteira, para não estragar texto
  que apenas contém o nome (`fulano` não mexe em `fulanos`).

## Alternativas
- Deixar quem chama limpar a saída: cada programa teria de lembrar, e um só esquecimento vaza o dado.
- Trocar por um valor aleatório estável (hash): esconde o dado, mas dificulta ler o caminho; `~` é o que o usuário já conhece.

## Consequências
- Um nome que coincide com uma palavra comum de 3 letras ou mais é trocado onde aparecer como palavra inteira.
- Os testes usam nomes fictícios e passam a pasta, o usuário e o computador por parâmetro, sem depender da máquina onde rodam.

## No código
- `hw_ai_probe/inventario/comum.py` (`sanitizar`)
- `testes/unidade/test_inv_comum.py::test_sanitizar_tira_pasta_do_usuario_usuario_e_computador`
- `testes/unidade/test_inv_levantar.py::test_saida_sem_usuario_nem_computador`
- `testes/unidade/test_regressoes_inventario_console.py::test_erro_do_console_nao_mostra_a_pasta_do_usuario`
