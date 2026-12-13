# ADR-0009: Instruções da CPU pelo cpuid, habilitadas pelo sistema

Data: 2026-12-12

## Status
Aceito

## Contexto
O declarado da CPU depende das instruções vetoriais (AVX2, AVX-VNNI, AVX-512, AMX) e de quantos núcleos são de desempenho ou
eficientes. No Windows, as APIs do sistema não informam o AVX-VNNI. O `cpuid` diz o que a CPU tem, mas o sistema pode não ter
habilitado o estado de AVX-512 ou AMX; sem isso a instrução não roda.

## Decisão
- No Windows x64, a lib lê o `cpuid` com um trecho fixo de código de máquina (24 bytes) numa página que nasce gravável e
  vira só leitura e execução antes de rodar (W^X): o AVX-VNNI não tem API. O XCR0 vem da API do sistema
  (`GetEnabledXStateFeatures`), sem código de máquina.
- O `cpuid` lê a folha 1 (FMA, F16C) e a folha 7 (BMI2, AVX-VNNI, AVX-512, AMX), para o resultado não depender do NumPy, que é
  opcional: sem ele, faltavam FMA, F16C e BMI2, e o fp16 declarado da CPU caía pela metade.
- AVX-512 e AMX só contam se o XCR0 mostra o estado habilitado; FMA, F16C e AVX-VNNI, se o estado AVX estiver habilitado.
- Em CPU híbrida, o núcleo eficiente conta metade no declarado; no Linux, os núcleos de baixo consumo contam como eficientes.
- Se o sistema não deixar executar a página, a lib segue sem essas instruções.

## Alternativas
- Página gravável e executável ao mesmo tempo: mais simples, mas dispara antivírus e políticas corporativas.
- Depender de pacotes externos (py-cpuinfo): fere o núcleo sem dependências (ADR-0002).

## Consequências
- O declarado da CPU reflete o que roda de fato nesta instalação do sistema.
- Um antivírus mais rígido pode bloquear a página; a lib segue com o que as APIs informam.

## No código
- `hw_ai_probe/inventory/instructions.py` (`_execute_code`, `cpuid`, `xcr0`, `enabled`)
- `hw_ai_probe/ai.py` (`EFFICIENT_CORE_FACTOR`), `hw_ai_probe/inventory/linux.py` (`_hybrid`)
- `tests/guards/test_security.py` (`test_the_cpuid_page_is_never_writable_and_executable_at_once`)
