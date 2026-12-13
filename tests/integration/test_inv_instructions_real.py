"""os testes de test_inv_instructions.py que leem a máquina de verdade (o resultado varia por máquina; só o formato e a conferência)."""
import ctypes
import os
import sys
import types

import pytest

from hw_ai_probe.inventory import instructions

COD = {nome: cod for cod, nome in instructions.PF_WINDOWS}


@pytest.mark.skipif(sys.platform != 'win32', reason='só no Windows')
def test_fumaca_a_funcao_de_verdade_inclui_tudo_da_api():
    f = ctypes.windll.kernel32.IsProcessorFeaturePresent
    da_api = [nome for cod, nome in instructions.PF_WINDOWS if f(cod)]
    r = instructions.do_windows()
    assert isinstance(r, list) and all(isinstance(n, str) for n in r)
    assert r[:len(da_api)] == da_api and len(r) == len(set(r))


def test_o_cpuid_de_verdade_e_as_instrucoes_do_inventario():
    """no Windows de 64 bits, o cpuid real responde e o que ele diz entra nas instruções da CPU"""
    import ctypes, os, platform, pytest
    if os.name != 'nt' or ctypes.sizeof(ctypes.c_void_p) != 8 or platform.machine().lower() not in ('amd64', 'x86_64'):
        pytest.skip('o cpuid direto é do Windows x64')
    from hw_ai_probe.inventory import instructions
    regs = instructions.cpuid(0, 0)
    if regs is None: pytest.skip('o sistema não deixa executar a página do cpuid (ACG); a lib segue sem')   # no CI pode acontecer
    assert len(regs) == 4 and regs[0] >= 7                                                  # a folha máxima
    extras = instructions.habilitadas(instructions.de_cpuid({(7, 0): instructions.cpuid(7, 0), (7, 1): instructions.cpuid(7, 1)}), instructions.xcr0())
    assert set(extras) <= set(instructions.do_windows())   # filtrado pelo XCR0, como o do_windows (uma VM pode ter AVX-512 sem o estado)


def test_o_xcr0_vem_da_api_do_sistema():
    """o estado que o sistema habilitou (XCR0) vem de GetEnabledXStateFeatures, uma API do Windows: só o cpuid continua como trecho
    de código de máquina (o AVX-VNNI não tem API)"""
    import platform
    from hw_ai_probe.inventory import instructions
    if os.name != 'nt' or platform.machine().lower() not in ('amd64', 'x86_64'): pytest.skip('só no Windows x64')
    assert not hasattr(instructions, 'CODIGO_XGETBV_WIN64')
    x = instructions.xcr0()
    assert isinstance(x, int) and x & 0b111 == 0b111                       # x87, SSE e AVX habilitados em qualquer Windows atual
