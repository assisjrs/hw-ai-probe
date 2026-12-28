# Decisões de arquitetura (ADRs)

Cada arquivo guarda uma decisão: o contexto, o que foi decidido, as alternativas, as consequências e a evidência medida, com a
data. Um ADR aceito não é reescrito: se a decisão muda, um ADR novo a substitui e o antigo passa a "Substituído por ADR-NNNN".
O modelo está em [0000-modelo.md](0000-modelo.md). No código, um comentário pode apontar o ADR (`ADR-0007`) quando a decisão
não é óbvia pela leitura.

| ADR | Decisão | Status |
|---|---|---|
| [0001](0001-a-lib-mede-e-nao-decide.md) | A lib mede e não decide | Aceito |
| [0002](0002-nucleo-sem-dependencias-e-runtimes-isolados.md) | Núcleo sem dependências e runtimes de IA em processo isolado | Aceito |
| [0003](0003-sem-rede.md) | A lib não usa a rede | Aceito |
| [0004](0004-dispositivos-sem-marca.md) | Dispositivos por tipo e número, sem marca | Aceito |
| [0005](0005-contrato-das-saidas.md) | Um contrato para todas as saídas | Aceito |
| [0006](0006-capacidade-de-ia-sintetica-e-conferida.md) | Capacidade de IA sintética, conferida e pela precisão real | Aceito |
| [0007](0007-banda-em-varios-tamanhos.md) | Banda de memória em vários tamanhos, acima do cache | Aceito |
| [0008](0008-score-de-ia.md) | Score de IA do chip e da máquina | Aceito |
| [0009](0009-instrucoes-da-cpu.md) | Instruções da CPU pelo cpuid, habilitadas pelo sistema | Aceito |
| [0010](0010-int4-e-tokens-por-segundo.md) | Geração de LLM em int4 e o teto de tokens por segundo | Substituído por ADR-0021 |
| [0011](0011-suporte-oficial.md) | Suporte oficial: Windows primeiro, Linux depois | Substituído por ADR-0019 |
| [0012](0012-saida-sem-dados-pessoais.md) | A saída não mostra a pasta do usuário nem os nomes de usuário e de máquina | Aceito |
| [0013](0013-todo-benchmark-se-confere.md) | Todo benchmark se confere: sem medida não conferida | Aceito |
| [0014](0014-medida-cabe-na-ram-livre.md) | A medida de IA só usa tamanhos que cabem na RAM livre | Aceito |
| [0015](0015-medida-pelo-directml.md) | A medida de IA pelo DirectML roda só na GPU e sem cálculo antecipado | Aceito |
| [0016](0016-bloco-da-memoria-conforme-o-cache.md) | O bloco do benchmark de memória segue o cache da máquina e cabe na RAM livre | Aceito |
| [0017](0017-precisao-que-o-chip-nao-tem-fica-de-fora.md) | Uma precisão que o chip não roda nativamente fica de fora, sem reprovar a medida | Aceito |
| [0018](0018-condicoes-da-medida.md) | O resultado diz em que condições mediu: perfil de energia e temperaturas | Aceito |
| [0019](0019-windows-e-linux-iguais.md) | Windows e Linux têm o mesmo suporte | Aceito |
| [0020](0020-chip-lento-e-prazo-da-medida.md) | Um teste lento é medido por uma execução, e a medida tem prazo | Aceito |
| [0021](0021-faixa-de-tamanhos-de-llm-por-chip.md) | Cada chip mostra uma faixa de três tamanhos de LLM, os maiores que cabem na sua memória | Aceito |
| [0022](0022-gpu-integrada-no-linux-pela-topologia-pci.md) | No Linux, a GPU integrada é reconhecida pela topologia PCI | Aceito |
| [0023](0023-telemetria-dos-runtimes-desligada.md) | A telemetria própria dos runtimes de IA sai desligada | Aceito |
| [0024](0024-banda-pelo-vulkan.md) | O Vulkan mede só a banda de memória das GPUs | Aceito |
| [0025](0025-int4-conferido-pela-ram.md) | O teste int4 também se confere pela RAM que o modelo compilado ocupa | Substituído por ADR-0036 |
| [0026](0026-trabalhos-juntos-no-mesmo-chip.md) | Quantos trabalhos cabem juntos num chip se mede com cópias em processos próprios | Aceito |
| [0027](0027-limite-real-da-memoria-da-placa.md) | O limite da memória da placa é onde a leitura cai, não onde a alocação falha | Aceito |
| [0028](0028-imagem-sem-ia-por-chip.md) | O trabalho de imagem sem IA conta a ida e a volta do quadro | Aceito |
| [0029](0029-video-pelo-ffmpeg.md) | O motor de vídeo de cada chip é medido pelo ffmpeg | Aceito |
| [0030](0030-programa-de-quem-chama.md) | Um benchmark roda o programa de quem chama e confere a resposta | Aceito |
| [0031](0031-estado-da-tela-na-medida.md) | O resultado de cada benchmark diz se a tela estava ligada | Aceito |
| [0032](0032-smoke-test-da-versao-instalada.md) | A versão instalada passa por um smoke test, que cresce a cada versão | Substituído por ADR-0045 |
| [0033](0033-memoria-que-o-sistema-ainda-promete.md) | A memória livre inclui o que o sistema ainda pode prometer aos programas | Aceito |
| [0034](0034-pico-de-memoria-das-execucoes.md) | Cada execução vigiada pode guardar o seu pico de memória | Aceito |
| [0035](0035-runtime-so-mede-chip-para-o-qual-foi-feito.md) | Um runtime só mede o chip para o qual foi feito, salvo quando pedido | Aceito |
| [0036](0036-int4-em-fp32-quando-o-fp16-desempacota.md) | O teste int4 tenta o cálculo em fp32 quando em fp16 o runtime desempacota os pesos | Aceito |
| [0037](0037-benchmark-em-processo-separado.md) | Um benchmark pode rodar em um processo separado, com tempo-limite | Aceito |
| [0038](0038-commit-livre-antes-de-encher-a-placa.md) | O commit livre é conferido antes de encher a placa | Aceito |
| [0039](0039-sobras-de-pastas-temporarias.md) | O próximo benchmark remove as pastas temporárias que um anterior não conseguiu remover | Aceito |
| [0040](0040-placa-de-cada-processo.md) | Cada processo diz a sua placa, pelo uuid e pelo índice do runtime | Aceito |
| [0041](0041-programas-que-usam-cada-chip.md) | Os programas que usam cada chip vêm dos contadores por processo do Windows | Aceito |
| [0042](0042-placas-iguais-pelo-endereco-pci.md) | No Windows, a leitura de cada placa é ligada pelo endereço PCI | Aceito |
| [0043](0043-indice-de-placas-iguais.md) | O índice de cada runtime vai para a placa de mesmo endereço PCI | Aceito |
| [0044](0044-placas-iguais-no-vulkan-openvino-e-rocm.md) | Vulkan, OpenVINO e ROCm também ligam placas iguais pelo endereço PCI | Aceito |
| [0045](0045-smoke-test-dentro-do-pacote.md) | O smoke test vai no pacote e serve em qualquer máquina | Aceito |
