# Segurança

## Como relatar uma vulnerabilidade
Não abra uma issue pública. Use o relato privado do GitHub: na página do repositório
(https://github.com/assisjrs/hw-ai-probe), aba **Security** → **Report a vulnerability** (os avisos de segurança do repositório).
Descreva o que acontece, em que sistema e versão, e como reproduzir; a resposta vem pelo mesmo canal.

## O que a lib faz e que importa para quem avalia a segurança
- **Código de máquina fixo no Windows x64.** Para ler as instruções da CPU, ela roda um trecho de 24 bytes (o `cpuid`), escrito
  numa página de memória que primeiro é gravável e depois vira executável, nunca as duas coisas ao mesmo tempo (W^X). Se o
  sistema bloquear isso, a lib segue sem o dado, em silêncio (ADR-0009).
- **Roda outros interpretadores Python.** Para sondar os runtimes de IA (OpenVINO, CUDA e outros), executa os Python que o próprio
  usuário configurou, sempre com `-I` (sem o diretório atual nem variáveis de ambiente no caminho de importação) e com tempo
  limite (ADR-0002). Ela nunca procura um Python que o usuário não indicou nem instala nada.
- **Nunca usa a rede.** Nenhum módulo importa algo de rede, e uma guarda dos testes confere isso (ADR-0003).
- **Desliga a telemetria dos runtimes que executa.** Alguns runtimes de IA têm telemetria própria (o OpenVINO tenta mandar um
  evento de uso a um servidor de análise quando é importado). A lib usa o opt-out oficial de cada um: toda sonda e medida do
  OpenVINO roda com `OPENVINO_TELEMETRY_OPTOUT=1`, sem trocar um valor que o ambiente já defina, e o script de medida do DirectML
  chama `disable_telemetry_events()` do ONNX Runtime antes de cada sessão (ADR-0023).
- **Só escreve onde mandam** (`--file`, `--folder`, `--log`) e a saída não leva nomes de pessoa, de computador nem a pasta pessoal
  (ADR-0012).
