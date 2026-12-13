"""O conftest trocava DXGI, DXCore, registro e memória por dublês também aqui, e a 'integração' testava
o inventário com fontes falsas. Nesta pasta as fontes são as de verdade."""
from hw_ai_probe.inventario import comum, dxcore, dxgi


def test_a_integracao_usa_as_fontes_de_verdade():
    from hw_ai_probe.inventario import instrucoes
    for f, modulo in ((dxgi.listar, 'hw_ai_probe.inventario.dxgi'), (dxcore.listar, 'hw_ai_probe.inventario.dxcore'),
                      (instrucoes.cpuid, 'hw_ai_probe.inventario.instrucoes'), (comum._cache_padrao, 'hw_ai_probe.inventario.comum'),
                      (comum._classes_padrao, 'hw_ai_probe.inventario.comum'),
                      (comum._registro_padrao, 'hw_ai_probe.inventario.comum'), (comum._memoria_padrao, 'hw_ai_probe.inventario.comum')):
        assert f.__module__ == modulo, f'{f} is a test double here'


def test_nucleos_e_dxcore_de_verdade_so_conferem_o_formato():
    """o que a cobertura mostrou sem teste (0% e 30%): a contagem real de núcleos físicos e a lista real do DXCore (Windows)"""
    import os, pytest
    if os.name != 'nt': pytest.skip('GetLogicalProcessorInformation e DXCore são do Windows')
    from hw_ai_probe.inventario import windows
    n = windows.nucleos_fisicos()
    assert isinstance(n, int) and 0 < n <= (os.cpu_count() or n)
    adaptadores = dxcore.listar()
    assert isinstance(adaptadores, list) and all({'luid', 'name', 'hardware'} <= set(a) for a in adaptadores)


def test_o_cache_de_verdade_so_confere_o_formato():
    """o maior cache do processador (L3), pelo sistema: inteiro em MB, ou None"""
    c = comum._cache_padrao()
    assert c is None or (isinstance(c, (int, float)) and 0 < c < 4096)


def test_os_nucleos_por_classe_de_eficiencia_de_verdade():
    import os, pytest
    if os.name != 'nt': pytest.skip('GetLogicalProcessorInformationEx é do Windows')
    from hw_ai_probe.inventario import windows
    classes = windows.nucleos_por_eficiencia()
    assert classes and sum(classes.values()) == windows.nucleos_fisicos() and all(isinstance(k, int) for k in classes)
