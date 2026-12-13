"""CPU instructions on Windows: the system API first, then whatever extra NumPy (if present) sees.
Nothing depends on this machine's CPU or on NumPy being installed: the API and NumPy are fake."""
import ctypes
import sys
import types

import pytest

from hw_ai_probe.inventory import instructions

CODES = {name: code for code, name in instructions.PF_WINDOWS}


def _fake_api(monkeypatch, present):
    """fake IsProcessorFeaturePresent: only the names in `present` answer True"""
    codes = {CODES[n] for n in present}
    k32 = types.SimpleNamespace(IsProcessorFeaturePresent=lambda c: c in codes)
    monkeypatch.setattr(ctypes, 'windll', types.SimpleNamespace(kernel32=k32), raising=False)


def _fake_numpy(monkeypatch, keys, module='numpy._core._multiarray_umath'):
    """fake NumPy in sys.modules, with the given __cpu_features__; the other path (1.x or 2.x) is taken offline"""
    other = 'numpy.core._multiarray_umath' if module.startswith('numpy._core') else 'numpy._core._multiarray_umath'
    parent = module.rsplit('.', 1)[0]
    umath = types.ModuleType(module)
    umath.__cpu_features__ = keys
    for name, mod in (('numpy', types.ModuleType('numpy')), (parent, types.ModuleType(parent)), (module, umath)):
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setitem(sys.modules, other, None)
    monkeypatch.setitem(sys.modules, other.rsplit('.', 1)[0], None)


def _broken_numpy(monkeypatch):
    """NumPy that does not import (as if it were not installed)"""
    for name in ('numpy', 'numpy._core', 'numpy._core._multiarray_umath', 'numpy.core', 'numpy.core._multiarray_umath'):
        monkeypatch.setitem(sys.modules, name, None)


def test_numpy_adds_after_the_api_without_repeating(monkeypatch):
    _fake_api(monkeypatch, ['sse', 'avx', 'avx2'])
    _fake_numpy(monkeypatch, {'SSE': True, 'AVX': True, 'AVX2': True, 'FMA3': True, 'F16C': True, 'BMI2': True, 'AVX512F': False})
    r = instructions.from_windows()
    assert r[:3] == ['sse', 'avx', 'avx2']
    assert sorted(r[3:]) == ['bmi2', 'f16c', 'fma']
    assert len(r) == len(set(r))


def test_numpy_maps_to_the_canonical_names(monkeypatch):
    _fake_api(monkeypatch, [])
    _fake_numpy(monkeypatch, {'AVX512VNNI': True, 'AVX512BF16': True, 'AVX512FP16': True, 'SSE41': True, 'SSE42': True, 'SSE3': True})
    r = instructions.from_windows()
    assert {'avx512_vnni', 'avx512_bf16', 'avx512_fp16', 'sse4_1', 'sse4_2', 'sse3'} <= set(r)
    assert all(n in instructions.FLAGS_LINUX.values() for n in r)


def test_numpy_counts_only_what_is_true_and_ignores_the_unknown(monkeypatch):
    _fake_api(monkeypatch, [])
    _fake_numpy(monkeypatch, {'FMA3': False, 'F16C': True, 'NEW_THING': True, 'BMI2': 'maybe', 'AVX2': None})
    assert instructions.from_windows() == ['f16c']


def test_numpy_1x_also_works(monkeypatch):
    _fake_api(monkeypatch, [])
    _fake_numpy(monkeypatch, {'FMA3': True}, module='numpy.core._multiarray_umath')
    assert instructions.from_windows() == ['fma']


def test_numpy_gives_bf16_and_int8_in_precisions(monkeypatch):
    _fake_api(monkeypatch, ['sse'])
    _fake_numpy(monkeypatch, {'AVX512BF16': True, 'AVX512VNNI': True})
    assert instructions.cpu_precisions(instructions.from_windows()) == ['fp32', 'bf16', 'int8']


@pytest.mark.parametrize('defect', ['no_numpy', 'no_attribute', 'strange_value', 'explodes'])
def test_any_numpy_failure_goes_back_to_the_previous_behavior(monkeypatch, defect):
    _fake_api(monkeypatch, ['sse', 'sse2', 'avx'])
    if defect == 'no_numpy': _broken_numpy(monkeypatch)
    else:
        _fake_numpy(monkeypatch, {})
        umath = sys.modules['numpy._core._multiarray_umath']
        if defect == 'no_attribute': del umath.__cpu_features__
        elif defect == 'strange_value': umath.__cpu_features__ = 42
        else:
            class Map(dict):
                def items(self): raise RuntimeError('boom')
            umath.__cpu_features__ = Map(FMA3=True)
    assert instructions.from_windows() == ['sse', 'sse2', 'avx']


def test_numpy_is_not_imported_with_the_module(monkeypatch):
    import importlib
    _broken_numpy(monkeypatch)                      # if NumPy were imported on load, this would blow up
    importlib.reload(instructions)
    assert instructions.from_flags(['avx2', 'fma']) == ['avx2', 'fma']


# ---------------- the real cpuid on Windows ----------------
def test_cpuid_bits_become_the_names():
    """NumPy and IsProcessorFeaturePresent do not report AVX-VNNI or AMX; cpuid leaf 7 does"""
    from hw_ai_probe.inventory import instructions
    bit = lambda *n: sum(1 << x for x in n)
    leaves = {(7, 0): (0, bit(16), bit(11), bit(22, 23, 24, 25)), (7, 1): (bit(4, 5), 0, 0, 0)}
    assert set(instructions.names_from_leaves(leaves)) == {'avx512f', 'avx512_vnni', 'avx512_fp16', 'amx_bf16', 'amx_tile', 'amx_int8',
                                                'avx_vnni', 'avx512_bf16'}
    assert instructions.names_from_leaves({(7, 0): (0, 0, 0, 0), (7, 1): (bit(4), 0, 0, 0)}) == ['avx_vnni']
    assert instructions.names_from_leaves({}) == []


def test_avx512_and_amx_count_only_if_the_system_enabled_them():
    """cpuid says what the CPU has; XCR0 (through the system API) says what the system enabled. AMX or AVX-512 turned off by the
    system must not inflate the declared figure"""
    from hw_ai_probe.inventory import instructions
    everything = ['avx_vnni', 'avx512f', 'avx512_vnni', 'amx_tile', 'amx_int8']
    avx = 0b110; avx512 = 0b11100000; amx = (1 << 17) | (1 << 18)
    assert instructions.enabled(everything, avx) == ['avx_vnni']
    assert instructions.enabled(everything, avx | avx512) == ['avx_vnni', 'avx512f', 'avx512_vnni']
    assert instructions.enabled(everything, avx | avx512 | amx) == everything
    assert instructions.enabled(everything, None) == []                                  # without knowing XCR0: nothing that depends on it


def test_without_numpy_cpuid_still_reports_fma_f16c_and_bmi2():
    """NumPy is optional: without it, fma, f16c (leaf 1, ECX bits 12 and 29) and bmi2 (leaf 7, EBX bit 8) were missing, and the
    CPU estimate used a lower rate (the declared fp16 halved). fma and f16c need the AVX state enabled in XCR0"""
    leaves = {(1, 0): (0, 0, (1 << 12) | (1 << 29), 0), (7, 0): (0, 1 << 8, 0, 0), (7, 1): (0, 0, 0, 0)}
    assert sorted(instructions.names_from_leaves(leaves)) == ['bmi2', 'f16c', 'fma']
    assert sorted(instructions.enabled(['fma', 'f16c', 'bmi2'], 0b111)) == ['bmi2', 'f16c', 'fma']
    assert instructions.enabled(['fma', 'f16c', 'bmi2'], 0b11) == ['bmi2']
