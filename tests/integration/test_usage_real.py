"""the tests of test_usage.py that read the real machine (the result varies by machine; only the shape and the check)."""
import json, os, types

from hw_ai_probe import usage

SAMPLES = [
    {'c': 'utilization percentage', 'i': 'pid_10_luid_0x00000000_0x000000a1_phys_0_eng_0_engtype_3d', 'v': 30.0},
    {'c': 'utilization percentage', 'i': 'pid_11_luid_0x00000000_0x000000a1_phys_0_eng_0_engtype_3d', 'v': 25.0},   # same engine: sums
    {'c': 'utilization percentage', 'i': 'pid_10_luid_0x00000000_0x000000a1_phys_0_eng_5_engtype_copy', 'v': 70.0},
    {'c': 'utilization percentage', 'i': 'pid_12_luid_0x00000000_0x000000b2_phys_0_eng_0_engtype_3d', 'v': 2.0},
    {'c': 'utilization percentage', 'i': 'pid_13_luid_0x00000000_0x000000c3_phys_0_eng_0_engtype_neural', 'v': 40.0},
    {'c': 'utilization percentage', 'i': 'pid_14_luid_0x00000000_0x000000d4_phys_0_eng_0_engtype_3d', 'v': 1.0},     # the software adapter
    {'c': 'dedicated usage', 'i': 'luid_0x00000000_0x000000a1_phys_0', 'v': 2048 * 1048576},
    {'c': 'shared usage', 'i': 'luid_0x00000000_0x000000a1_phys_0', 'v': 100 * 1048576},
    {'c': 'dedicated usage', 'i': 'luid_0x00000000_0x000000b2_phys_0', 'v': 0},
    {'c': 'shared usage', 'i': 'luid_0x00000000_0x000000b2_phys_0', 'v': 1378 * 1048576},
    {'c': 'shared usage', 'i': 'luid_0x00000000_0x000000c3_phys_0', 'v': 50 * 1048576}]
DXGI = [{'index': 0, 'name': 'Fake iGPU', 'luid': '0x00000000_0x000000b2', 'dedicated_mb': 128, 'shared_mb': 18000, 'software': False},
        {'index': 1, 'name': 'Fake Discrete 8G', 'luid': '0x00000000_0x000000a1', 'dedicated_mb': 7956, 'shared_mb': 18000, 'software': False},
        {'index': 2, 'name': 'Basic Render', 'luid': '0x00000000_0x000000d4', 'dedicated_mb': 0, 'shared_mb': 18000, 'software': True}]


def test_real_ram_only_checks_the_shape():
    m = usage._memory()
    assert m['memory_mb'] > 0 and 0 <= m['memory_available_mb'] <= m['memory_mb']
    if m['commit_limit_mb'] is None: assert os.name != 'nt' and m['commit_available_mb'] is None
    else: assert 0 <= m['commit_available_mb'] <= m['commit_limit_mb']


def test_real_counters_through_pdh_on_windows():
    """the English names work in any Windows language (Get-Counter failed on a Portuguese Windows); only the shape"""
    import os, pytest
    if os.name != 'nt': pytest.skip('PDH is Windows-only')
    samples = usage.pdh_counters()                                        # a Windows without one counter does not fail the library
    assert isinstance(samples, list) and all(set(a) == {'c', 'i', 'v'} for a in samples)


def test_real_adapter_addresses_only_check_the_shape():
    """the graphics kernel answers for each adapter that DXGI lists: a PCI address, or None for one that is not on PCI (software, virtual)"""
    import re, pytest
    if os.name != 'nt': pytest.skip('D3DKMT is Windows-only')
    from hw_ai_probe.inventory import adapter_address, dxgi
    slots = [adapter_address.pci_slot(a['luid']) for a in dxgi.list_all()]
    assert all(s is None or re.fullmatch(r'[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]', s) for s in slots)
    assert adapter_address._gdi32() is not None                                 # the functions exist, with these names
