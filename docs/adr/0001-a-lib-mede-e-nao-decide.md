# ADR-0001: A lib mede e não decide

Data: 2026-12-10

## Status
Aceito

## Contexto
Saber o hardware de uma máquina (dispositivos, memória, runtimes, uso ao vivo, desempenho) é útil para qualquer programa que
distribui trabalho entre chips. Escolher onde e quando rodar cada tarefa depende de política: preferências, travas, filas,
limites, custo. Misturar as duas coisas prende a lib à política de um programa só.

## Decisão
A hw-ai-probe responde "que hardware é este e como ele rende" e nada além. Não escolhe chip, não guarda preferências nem
travas, não conhece tarefas nem modelos de IA. Quem decide é o programa que usa a lib.

## Alternativas
- Uma lib que também escolhe o melhor dispositivo para cada tarefa: exigiria conhecer as tarefas e as regras de cada usuário.
- Medidas por modelo de IA (benchmarks com modelos reais): dependem de pesos, licenças e versões; ficam com quem usa a lib.

## Consequências
- A saída é dado medido ou declarado, nunca recomendação: não há campo "melhor dispositivo para X".
- A capacidade de IA é sintética e sem modelos (ADR-0006).
- O que é estado (preferências, reservas, filas) não mora aqui; a lib não guarda estado entre chamadas, salvo a própria
  configuração (`~/.hw-ai-probe/config.json`) e os arquivos que quem chama indicar.

## No código
- `hw_ai_probe/contract.json` e `hw_ai_probe/commands.py`: nenhum campo nem comando devolve um "melhor
  dispositivo"; os comandos só leem (`get`, `describe`, `scan`) ou medem (`run benchmark`)
- `hw_ai_probe/measurements.py` (só o que foi medido)
- `AGENTS.md`, seção "Product: what this library is (and is not)"
