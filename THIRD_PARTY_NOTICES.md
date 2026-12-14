# Licenças de terceiros

A licença do hw-ai-probe é a MIT ([LICENSE](LICENSE)). O núcleo usa só a biblioteca padrão do Python: **nenhum código de terceiros
é distribuído junto, incorporado ou ligado à lib.** Os itens abaixo são programas e bibliotecas que a lib **procura e chama em
tempo de execução, se já estiverem instalados** na máquina (os plugins de backend e os coletores do sistema), e as ferramentas de
desenvolvimento. Cada um segue a própria licença, que vale para quem o instala.

## Usados em tempo de execução, se presentes (opcionais)
| Item | Para quê | Como a lib usa | Licença |
|---|---|---|---|
| OpenVINO (Intel) | backend `openvino`: dispositivos CPU, GPU e NPU | importa o módulo `openvino` neste Python ou noutro ambiente configurado | Apache-2.0 |
| ONNX Runtime (+ DirectML) | backend `directml`: GPUs no Windows, e a medida de IA delas (`run benchmark ai`) | importa `onnxruntime` neste Python ou noutro ambiente; mede executando um script no Python que tem o DirectML | MIT |
| ONNX (pacote `onnx`) | monta os modelos de teste da medida DirectML | importado pelo script de medida, no Python do DirectML | Apache-2.0 |
| NumPy | instruções da CPU (FMA, F16C, AVX-512…) no Windows; dados e conferência das medidas OpenVINO, DirectML e Vulkan | importa `numpy`, se houver, só para ler o que ele detecta; importado pelos scripts de medida, no Python do runtime | BSD-3-Clause |
| nvidia-smi (driver NVIDIA) | backend `cuda` e uso ao vivo da GPU NVIDIA | executa o programa que vem com o driver | proprietária (NVIDIA), parte do driver; não distribuída |
| PyTorch (com CUDA) | a medida de IA das placas NVIDIA (`run benchmark ai`) | executa um script no Python que tem o `torch` (o da configuração ou achado na busca) | BSD-3-Clause |
| CUDA driver API (`nvcuda.dll` / `libcuda.so.1`, driver NVIDIA) | os TOPS e a banda declarados das placas NVIDIA (`get capability`) | carrega a biblioteca que vem com o driver e lê atributos da placa | proprietária (NVIDIA), parte do driver; não distribuída |
| vulkaninfo (Vulkan SDK / Khronos) | backend `vulkan` | executa o programa | Apache-2.0 |
| wgpu (wgpu-py e wgpu-native) | a medida de banda das GPUs pelo Vulkan (`run benchmark ai`) | executa um script no Python que tem o `wgpu` | BSD-2-Clause (wgpu-py); MIT ou Apache-2.0 (wgpu-native) |
| rocm-smi (AMD ROCm) | backend `rocm` | executa o programa | MIT |
| Windows: PowerShell, `Get-CimInstance`, registro, DXGI, DXCore, contadores de desempenho (PDH), gerenciador de dispositivos (cfgmgr32) | inventário e uso no Windows | chama componentes do sistema operacional | componentes do Windows (Microsoft) |
| Linux: `/proc`, `/sys`, `lspci` (pciutils) | inventário no Linux | lê arquivos do sistema; executa o `lspci`, se houver | `lspci`: GPL-2.0 (só executado, não ligado) |
| macOS: `sysctl`, `system_profiler` | inventário no macOS e backend `metal` | executa programas do sistema | componentes do macOS (Apple) |

## Desenvolvimento (não vão no pacote)
| Item | Para quê | Licença |
|---|---|---|
| pytest | rodar os testes | MIT |
| setuptools | montar o pacote | MIT |

Quem acrescenta um plugin, uma dependência ou uma ferramenta nova acrescenta a linha dela aqui.
