# ADR-0022: No Linux, a GPU integrada é reconhecida pela topologia PCI

Data: 2026-12-14

## Status
Aceito

## Contexto
No Windows, o próprio sistema diz se uma GPU é integrada (DXCore, `IsIntegrated`). Sem esse sinal, a regra é a pouca memória
dedicada com memória compartilhada (DXGI). O coletor do Linux não marcava nada: `shared_memory` só virava `true` quando um runtime
instalado (OpenVINO, Vulkan) dizia que a GPU era integrada. Sem runtime, uma Intel HD Graphics 520 saía como GPU dedicada, sem
memória e sem banda declarada no `get capability`, enquanto a mesma classe de GPU no Windows recebia a banda da RAM. A identidade do
dispositivo tem que vir do sistema (ADR-0004), e Windows e Linux têm o mesmo suporte (ADR-0019).

O Linux não expõe um "é integrada" comum a todos os drivers. O que ele expõe para todo dispositivo PCI é a topologia em
`/sys/devices`. Um dispositivo pendurado direto no barramento raiz (`/sys/devices/pci0000:00/0000:00:02.0`), sem ponte nem porta
acima, faz parte do complexo raiz, ou seja, do processador ou do chipset. Numa máquina física, uma placa dedicada fica atrás de uma
porta (`/sys/devices/pci0000:00/0000:00:1c.0/0000:01:00.0`). Numa máquina virtual, não: o barramento é virtual, e as nuvens põem a
placa repassada direto nele (por exemplo em `00:1e.0`).

## Decisão
No Linux, uma GPU que fica direto num barramento raiz PCI, sem ponte acima, e para a qual o driver não informa memória própria
(`mem_info_vram_total`) é integrada: `shared_memory: true`. Quando a topologia não é conhecida (sem os links do sysfs) ou o sistema
roda numa máquina virtual (a flag `hypervisor` da CPU), o coletor não adivinha: `shared_memory` fica `false`. Um runtime não muda o `shared_memory` da CPU, que é sempre o do coletor do sistema.

## Alternativas
- **Pouca memória dedicada (a regra de reserva do Windows, menos de 512 MB):** marcaria como integrada uma placa dedicada antiga
  de 256 MB, e nenhuma máquina, nova ou antiga, fica de fora. O driver da NVIDIA também não informa a memória pelo sysfs.
- **O nome do driver (`i915`, `xe`, `amdgpu`):** seria uma lista de marcas no núcleo (ADR-0004), e o `amdgpu` atende placas
  dedicadas e integradas.
- **O tipo de porta PCIe (Root Complex Integrated Endpoint) no espaço de configuração:** é o sinal exato, mas fica além dos 64
  primeiros bytes que um usuário sem root consegue ler.
- **Esperar um runtime instalado:** é o comportamento anterior. A resposta mudava conforme o que estava instalado.

## Consequências
- O inventário do Linux diz o mesmo que o do Windows sobre uma GPU integrada da Intel, sem runtime nenhum, e o `get capability`
  dá a ela a banda da RAM.
- Numa máquina virtual, a regra não vale: uma GPU integrada repassada a uma VM depende do runtime, como antes. O contrário
  seria pior: uma placa dedicada de nuvem tomada por integrada teria a memória contada como RAM, e oito placas pontuariam como uma.
- Uma APU que fica atrás de uma ponte interna (comum nas APUs AMD recentes, que ficam num barramento abaixo de uma ponte do
  processador) não é reconhecida por esta regra. Ela continua dependendo do runtime até existir um sinal do sistema para ela.
- O `Ctx` ganha `resolve` (o caminho real de um link do sysfs), que os testes trocam por um dicionário. Assim, a regra é testada
  também no Windows, sem links simbólicos.

## Evidência
Intel Core i7-6500U com HD Graphics 520 e GeForce 930M, Ubuntu 26.04, kernel 7.0: a HD 520 fica em
`/sys/devices/pci0000:00/0000:00:02.0` (link PCIe `Unknown`), e a 930M em `/sys/devices/pci0000:00/0000:00:1c.0/0000:01:00.0`
(PCIe 3.0 x4). Sem runtime, o coletor passou a dar `shared_memory: true` para a HD 520 e `false` para a 930M
([máquina de referência](../reference-machines/i7-6500u-930m-hd-520-ubuntu-26-04.md)).

## No código
`hw_ai_probe/inventory/linux.py` (`ROOT_BUS`, `on_root_bus`, `in_virtual_machine`, `_by_pci`), `hw_ai_probe/inventory/common.py` (`Ctx.resolve`;
`integrate` não muda o `shared_memory` da CPU), testes em `tests/unit/test_inv_linux.py` e `tests/unit/test_inv_common.py`.
