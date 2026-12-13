"""Instruções da CPU no Windows: a API do sistema primeiro, depois o que o NumPy (se houver) enxerga a mais.
Nada depende da CPU desta máquina nem de o NumPy estar instalado: a API e o NumPy são falsos."""
import ctypes
import sys
import types

import pytest

from hw_ai_probe.inventory import instructions

COD = {nome: cod for cod, nome in instructions.PF_WINDOWS}


def _api_falsa(monkeypatch, presentes):
    """IsProcessorFeaturePresent falso: só os nomes em `presentes` respondem True"""
    cods = {COD[n] for n in presentes}
    k32 = types.SimpleNamespace(IsProcessorFeaturePresent=lambda c: c in cods)
    monkeypatch.setattr(ctypes, 'windll', types.SimpleNamespace(kernel32=k32), raising=False)


def _numpy_falso(monkeypatch, chaves, modulo='numpy._core._multiarray_umath'):
    """NumPy falso em sys.modules, com o __cpu_features__ dado; o outro caminho (1.x ou 2.x) fica fora do ar"""
    outro = 'numpy.core._multiarray_umath' if modulo.startswith('numpy._core') else 'numpy._core._multiarray_umath'
    pai = modulo.rsplit('.', 1)[0]
    umath = types.ModuleType(modulo)
    umath.__cpu_features__ = chaves
    for nome, mod in (('numpy', types.ModuleType('numpy')), (pai, types.ModuleType(pai)), (modulo, umath)):
        monkeypatch.setitem(sys.modules, nome, mod)
    monkeypatch.setitem(sys.modules, outro, None)
    monkeypatch.setitem(sys.modules, outro.rsplit('.', 1)[0], None)


def _numpy_quebrado(monkeypatch):
    """NumPy que não importa (como se não estivesse instalado)"""
    for nome in ('numpy', 'numpy._core', 'numpy._core._multiarray_umath', 'numpy.core', 'numpy.core._multiarray_umath'):
        monkeypatch.setitem(sys.modules, nome, None)


def test_numpy_acrescenta_depois_da_api_sem_repetir(monkeypatch):
    _api_falsa(monkeypatch, ['sse', 'avx', 'avx2'])
    _numpy_falso(monkeypatch, {'SSE': True, 'AVX': True, 'AVX2': True, 'FMA3': True, 'F16C': True, 'BMI2': True, 'AVX512F': False})
    r = instructions.do_windows()
    assert r[:3] == ['sse', 'avx', 'avx2']
    assert sorted(r[3:]) == ['bmi2', 'f16c', 'fma']
    assert len(r) == len(set(r))


def test_numpy_mapeia_para_os_nomes_canonicos(monkeypatch):
    _api_falsa(monkeypatch, [])
    _numpy_falso(monkeypatch, {'AVX512VNNI': True, 'AVX512BF16': True, 'AVX512FP16': True, 'SSE41': True, 'SSE42': True, 'SSE3': True})
    r = instructions.do_windows()
    assert {'avx512_vnni', 'avx512_bf16', 'avx512_fp16', 'sse4_1', 'sse4_2', 'sse3'} <= set(r)
    assert all(n in instructions.FLAGS_LINUX.values() for n in r)


def test_numpy_so_conta_o_que_e_verdadeiro_e_ignora_o_desconhecido(monkeypatch):
    _api_falsa(monkeypatch, [])
    _numpy_falso(monkeypatch, {'FMA3': False, 'F16C': True, 'COISA_NOVA': True, 'BMI2': 'talvez', 'AVX2': None})
    assert instructions.do_windows() == ['f16c']


def test_numpy_1x_tambem_serve(monkeypatch):
    _api_falsa(monkeypatch, [])
    _numpy_falso(monkeypatch, {'FMA3': True}, modulo='numpy.core._multiarray_umath')
    assert instructions.do_windows() == ['fma']


def test_numpy_dá_bf16_e_int8_em_precisoes(monkeypatch):
    _api_falsa(monkeypatch, ['sse'])
    _numpy_falso(monkeypatch, {'AVX512BF16': True, 'AVX512VNNI': True})
    assert instructions.precisoes_cpu(instructions.do_windows()) == ['fp32', 'bf16', 'int8']


@pytest.mark.parametrize('defeito', ['sem_numpy', 'sem_atributo', 'valor_estranho', 'explode'])
def test_qualquer_falha_do_numpy_volta_ao_comportamento_de_antes(monkeypatch, defeito):
    _api_falsa(monkeypatch, ['sse', 'sse2', 'avx'])
    if defeito == 'sem_numpy': _numpy_quebrado(monkeypatch)
    else:
        _numpy_falso(monkeypatch, {})
        umath = sys.modules['numpy._core._multiarray_umath']
        if defeito == 'sem_atributo': del umath.__cpu_features__
        elif defeito == 'valor_estranho': umath.__cpu_features__ = 42
        else:
            class Mapa(dict):
                def items(self): raise RuntimeError('boom')
            umath.__cpu_features__ = Mapa(FMA3=True)
    assert instructions.do_windows() == ['sse', 'sse2', 'avx']


def test_o_numpy_nao_e_importado_com_o_modulo(monkeypatch):
    import importlib
    _numpy_quebrado(monkeypatch)                      # se importasse o NumPy na carga, aqui estouraria
    importlib.reload(instructions)
    assert instructions.de_flags(['avx2', 'fma']) == ['avx2', 'fma']


# ---------------- o cpuid de verdade no Windows ----------------
def test_os_bits_do_cpuid_viram_os_nomes():
    """o NumPy e o IsProcessorFeaturePresent não dizem o AVX-VNNI nem o AMX; a folha 7 do cpuid diz"""
    from hw_ai_probe.inventory import instructions
    bit = lambda *n: sum(1 << x for x in n)
    folhas = {(7, 0): (0, bit(16), bit(11), bit(22, 23, 24, 25)), (7, 1): (bit(4, 5), 0, 0, 0)}
    assert set(instructions.de_cpuid(folhas)) == {'avx512f', 'avx512_vnni', 'avx512_fp16', 'amx_bf16', 'amx_tile', 'amx_int8',
                                                'avx_vnni', 'avx512_bf16'}
    assert instructions.de_cpuid({(7, 0): (0, 0, 0, 0), (7, 1): (bit(4), 0, 0, 0)}) == ['avx_vnni']
    assert instructions.de_cpuid({}) == []


def test_avx512_e_amx_so_contam_se_o_sistema_habilitou():
    """o cpuid diz o que a CPU tem; o XCR0 (pela API do sistema) diz o que o sistema habilitou. AMX ou AVX-512 desligados pelo
    sistema não podem inflar o declarado"""
    from hw_ai_probe.inventory import instructions
    tudo = ['avx_vnni', 'avx512f', 'avx512_vnni', 'amx_tile', 'amx_int8']
    avx = 0b110; avx512 = 0b11100000; amx = (1 << 17) | (1 << 18)
    assert instructions.habilitadas(tudo, avx) == ['avx_vnni']
    assert instructions.habilitadas(tudo, avx | avx512) == ['avx_vnni', 'avx512f', 'avx512_vnni']
    assert instructions.habilitadas(tudo, avx | avx512 | amx) == tudo
    assert instructions.habilitadas(tudo, None) == []                                  # sem saber o XCR0: nada que dependa dele
