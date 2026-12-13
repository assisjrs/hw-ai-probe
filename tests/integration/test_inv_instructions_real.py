"""the tests of test_inv_instructions.py that read the real machine (the result varies by machine; only the shape and the check)."""
import ctypes
import os
import sys
import types

import pytest

from hw_ai_probe.inventory import instructions

CODES = {name: code for code, name in instructions.PF_WINDOWS}


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows only')
def test_smoke_real_function_includes_everything_from_the_api():
    f = ctypes.windll.kernel32.IsProcessorFeaturePresent
    from_api = [name for code, name in instructions.PF_WINDOWS if f(code)]
    r = instructions.from_windows()
    assert isinstance(r, list) and all(isinstance(n, str) for n in r)
    assert r[:len(from_api)] == from_api and len(r) == len(set(r))


def test_real_cpuid_and_the_inventory_instructions():
    """on 64-bit Windows, the real cpuid answers and what it says goes into the CPU instructions"""
    import ctypes, os, platform, pytest
    if os.name != 'nt' or ctypes.sizeof(ctypes.c_void_p) != 8 or platform.machine().lower() not in ('amd64', 'x86_64'):
        pytest.skip('direct cpuid is Windows x64 only')
    from hw_ai_probe.inventory import instructions
    regs = instructions.cpuid(0, 0)
    if regs is None: pytest.skip('the system does not allow executing the cpuid page (ACG); the library goes on without it')   # it can happen on CI
    assert len(regs) == 4 and regs[0] >= 7                                                  # the maximum leaf
    extras = instructions.enabled(instructions.names_from_leaves({(7, 0): instructions.cpuid(7, 0), (7, 1): instructions.cpuid(7, 1)}), instructions.xcr0())
    assert set(extras) <= set(instructions.from_windows())   # filtered by XCR0, like from_windows (a VM can have AVX-512 without the state)


def test_xcr0_comes_from_the_system_api():
    """the state the system enabled (XCR0) comes from GetEnabledXStateFeatures, a Windows API: only cpuid remains as a piece
    of machine code (AVX-VNNI has no API)"""
    import platform
    from hw_ai_probe.inventory import instructions
    if os.name != 'nt' or platform.machine().lower() not in ('amd64', 'x86_64'): pytest.skip('Windows x64 only')
    assert not hasattr(instructions, 'XGETBV_CODE_WIN64')
    x = instructions.xcr0()
    assert isinstance(x, int) and x & 0b111 == 0b111                       # x87, SSE and AVX enabled on any current Windows
