"""os testes de test_inv_backends.py que leem a máquina de verdade (o resultado varia por máquina; só o formato e a conferência)."""
import types

from hw_ai_probe.inventario import backends, comum
from hw_ai_probe.inventario.backends import cuda, directml, metal, openvino, rocm, vulkan

SMI = '0, Fake Discrete 8G, 8188, 555.10, 8.9\n'


def test_dxgi_de_verdade_so_confere_o_formato():
    import os, pytest
    if os.name != 'nt': pytest.skip('DXGI é do Windows')
    from hw_ai_probe.inventario import dxgi
    import importlib; real = importlib.reload(dxgi).listar()                 # o conftest troca o listar; aqui, o de verdade
    assert all(set(a) == {'index', 'name', 'vendor_id', 'device_id', 'dedicated_mb', 'shared_mb', 'software', 'luid'} for a in real)
    assert [a['index'] for a in real] == list(range(len(real)))
