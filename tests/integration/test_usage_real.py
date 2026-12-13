"""os testes de test_usage.py que leem a máquina de verdade (o resultado varia por máquina; só o formato e a conferência)."""
import json, types

from hw_ai_probe import usage

AMOSTRAS = [
    {'c': 'utilization percentage', 'i': 'pid_10_luid_0x00000000_0x000000a1_phys_0_eng_0_engtype_3d', 'v': 30.0},
    {'c': 'utilization percentage', 'i': 'pid_11_luid_0x00000000_0x000000a1_phys_0_eng_0_engtype_3d', 'v': 25.0},   # mesmo motor: soma
    {'c': 'utilization percentage', 'i': 'pid_10_luid_0x00000000_0x000000a1_phys_0_eng_5_engtype_copy', 'v': 70.0},
    {'c': 'utilization percentage', 'i': 'pid_12_luid_0x00000000_0x000000b2_phys_0_eng_0_engtype_3d', 'v': 2.0},
    {'c': 'utilization percentage', 'i': 'pid_13_luid_0x00000000_0x000000c3_phys_0_eng_0_engtype_neural', 'v': 40.0},
    {'c': 'utilization percentage', 'i': 'pid_14_luid_0x00000000_0x000000d4_phys_0_eng_0_engtype_3d', 'v': 1.0},     # o adaptador de software
    {'c': 'dedicated usage', 'i': 'luid_0x00000000_0x000000a1_phys_0', 'v': 2048 * 1048576},
    {'c': 'shared usage', 'i': 'luid_0x00000000_0x000000a1_phys_0', 'v': 100 * 1048576},
    {'c': 'dedicated usage', 'i': 'luid_0x00000000_0x000000b2_phys_0', 'v': 0},
    {'c': 'shared usage', 'i': 'luid_0x00000000_0x000000b2_phys_0', 'v': 1378 * 1048576},
    {'c': 'shared usage', 'i': 'luid_0x00000000_0x000000c3_phys_0', 'v': 50 * 1048576}]
DXGI = [{'index': 0, 'name': 'Fake iGPU', 'luid': '0x00000000_0x000000b2', 'dedicated_mb': 128, 'shared_mb': 18000, 'software': False},
        {'index': 1, 'name': 'Fake Discrete 8G', 'luid': '0x00000000_0x000000a1', 'dedicated_mb': 7956, 'shared_mb': 18000, 'software': False},
        {'index': 2, 'name': 'Basic Render', 'luid': '0x00000000_0x000000d4', 'dedicated_mb': 0, 'shared_mb': 18000, 'software': True}]


def test_a_ram_de_verdade_so_confere_o_formato():
    m = usage._memoria()
    assert m['memory_mb'] > 0 and 0 <= m['memory_available_mb'] <= m['memory_mb']


def test_os_contadores_de_verdade_pela_pdh_no_windows():
    """os nomes em inglês valem em qualquer idioma do Windows (o Get-Counter falhava num Windows em português); só o formato"""
    import os, pytest
    if os.name != 'nt': pytest.skip('PDH é do Windows')
    amostras = usage.contadores_pdh()                                        # um Windows sem um contador não reprova a lib
    assert isinstance(amostras, list) and all(set(a) == {'c', 'i', 'v'} for a in amostras)
