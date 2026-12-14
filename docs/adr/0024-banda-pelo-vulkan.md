# ADR-0024: O Vulkan mede só a banda de memória das GPUs

Data: 2026-12-14

## Status
Aceito

## Contexto
O backend `vulkan` só aparecia no inventário (pelo `vulkaninfo`): uma GPU que só tem Vulkan, como uma GPU integrada sem OpenVINO
nem DirectML, ou uma GPU no Linux sem ROCm, saía do `run benchmark ai` sem nenhuma medida. O Vulkan roda em GPUs de todos os
fabricantes, no Windows e no Linux.

Um teste de viabilidade com o `wgpu` (WebGPU sobre Vulkan, que compila os próprios shaders, sem o SDK do Vulkan) mostrou duas
coisas. A banda (matriz × vetor num compute shader) chega perto do que a placa promete e bate com os outros runtimes. A computação,
não: um matmul em shader portátil não usa as unidades de matriz da GPU (tensor cores e afins), que o WebGPU não expõe, e mede o
shader, não o chip.

## Decisão
- O plugin `vulkan` mede a banda de memória de cada GPU com Vulkan: matriz × vetor em fp32, uma workgroup por linha, conferido
  contra o NumPy (o vetor inteiro). Cada execução cronometrada submete tantas dispatches quantas enchem 200 ms (`RUN_TARGET_S`) e
  lê o resultado uma vez, para a leitura de volta pesar pouco; numa GPU lenta, uma por execução, e a regra da execução lenta
  (ADR-0020) compara a mesma unidade que é cronometrada. Os tamanhos são os de banda
  acima do maior cache de GPU (`gpu_bandwidth_sizes`, a mesma regra do DirectML, ADR-0007 e ADR-0015).
- Ele não mede TOPS. A resposta do script diz o que ele mede (`measured: ["bandwidth"]`). O que um runtime não tenta não reprova
  o chip: com Vulkan, int8 e fp16 ficam `null` e "not measured by vulkan" vai para o `check`, e o `checked` vale para o que ele
  mediu. Sem computação, o chip fica sem score (nada é inventado), mas tem os tetos de tokens/s de LLM, que dependem só da banda.
- Entre os runtimes de um chip, um com score passa à frente de um sem score; depois, um com computação conferida (TOPS) passa à
  frente de um que não mediu nenhuma; depois, o totalmente conferido passa à frente do parcial; depois, o maior score. Assim o
  Vulkan nunca esconde um runtime que mediu computação, nem um que ficou sem score (por exemplo, sem banda), e seus testes ainda
  aparecem em `tests`.
- O processo de medida acha a GPU pelo modelo PCI e pela ordem dentro desse modelo, e não pelo índice do `vulkaninfo`: o `wgpu`
  lista cada GPU uma vez por API, pula algumas e tem a própria ordem. Sem o modelo, não mede (sem palpite).
- O Python da medida precisa ter `wgpu` e `numpy` (o `wgpu` não traz o NumPy); um ambiente só com `wgpu` não é escolhido.
- `startup_s` é o tempo até a primeira banda conferida e `compile_s` o de montar o primeiro pipeline; `release_s` fica `null`, porque
  o `wgpu` libera os buffers depois.
- Vulkan mede GPUs de qualquer fabricante: o plugin não tem `can_measure`.

## Alternativas
- Medir também TOPS em shader portátil: o número seria o de um shader simples (0,5 TOPS numa placa de 85 TOPS em int8), muito
  abaixo do chip, e puxaria o score para baixo.
- Vulkan puro com cooperative matrix (as unidades de matriz pelo Vulkan): pede o SDK ou SPIR-V pronto no repositório, um kernel por
  arquitetura e muito mais código; fica para quando houver uma necessidade medida.
- Usar a melhor banda entre todos os runtimes do chip no score: a linha do chip deixaria de ser de um runtime só (`backend`),
  e o score mudaria em máquinas já medidas. A banda do Vulkan fica visível em `tests`; a escolha pode ser revista num ADR novo.

## Consequências
- Uma GPU com driver Vulkan e um Python com `wgpu` e `numpy` passa a ter banda medida e tetos de tokens/s, mesmo sem outro runtime.
- `--backend vulkan` mede só a banda, em segundos.
- A constante `LARGEST_GPU_CACHE_MB` sai do plugin DirectML e vai para `ai.py`, usada pelos dois.
- O guarda dos scripts de medida passa a exigir o arredondamento de TOPS só dos scripts que medem computação.

## Evidência
Core Ultra 7 155H com GeForce RTX 4060 Laptop (8 GB GDDR6, 256 GB/s declarados) e Arc integrada (2 × DDR5-5600, 89,6 GB/s),
Windows 11, `wgpu` 0.33, `run benchmark ai gpu.0 gpu.1 --backend vulkan` em 25 s: RTX 241,8 GB/s (94%; CUDA 248,2, DirectML 228,8),
Arc 68,7 GB/s (77%; OpenVINO 48,6, DirectML 71,1), erro relativo 0,0000 nos dois. A duração de cada execução pesa: na RTX, a 512 MB,
execuções de 10 ms deram 219 GB/s, de 50 ms 234,5 e de 200 ms 241,8, porque cada uma termina com uma leitura de volta. No teste de viabilidade, um matmul 2048 em shader
simples deu 0,5 TOPS na RTX e 0,2 TOPS na Arc.

## No código
- `hw_ai_probe/inventory/backends/vulkan.py` (`measure`, `_identity`, `MODULE`, `MEASURE_HINT`)
- `hw_ai_probe/inventory/backends/_measure_vulkan.py` (`pick`, `_case`, `_bandwidth`, `main`)
- `hw_ai_probe/ai.py` (`gpu_bandwidth_sizes`, `LARGEST_GPU_CACHE_MB`, `_from_runtime` com `measured`, a escolha do runtime em `measure`)
- `tests/unit/test_measure_vulkan.py`, `tests/unit/test_ai.py`, `tests/guards/test_measure_scripts.py`
