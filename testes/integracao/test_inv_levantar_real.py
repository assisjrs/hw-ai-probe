"""os testes de test_inv_levantar.py que leem a máquina de verdade (o resultado varia por máquina; só o formato e a conferência)."""
import json, os, re

from hw_ai_probe import inventario
from hw_ai_probe.inventario import comum, windows
from test_inv_windows import PS, registro_falso

RAIZ = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'hw_ai_probe')


def test_fumaca_o_inventario_de_verdade_so_confere_o_formato():
    inv = inventario.levantar()
    assert inv['schema'] == 'hw-ai-probe/inventory/v3' and inv['os']['system']
    tipos = {'cpu', 'gpu', 'npu', 'unknown', 'audio'}
    assert any(d['type'] == 'cpu' for d in inv['devices'])
    chaves = {'id', 'type', 'identified', 'vendor', 'name', 'model', 'driver_version', 'firmware_version', 'memory_mb', 'shared_memory', 'max_pcie_generation', 'max_pcie_lane_count', 'instructions', 'precisions', 'backends', 'hint', 'raw'}
    for d in inv['devices']:
        assert set(d) == chaves and d['type'] in tipos and re.fullmatch(r'[a-z]+\.\d+', d['id']) and isinstance(d['backends'], list)
    assert isinstance(inv['memory']['modules'], list) and isinstance(inv['disks'], list) and isinstance(inv['audio'], list)
    json.dumps(inv)


def test_o_link_pcie_de_verdade_so_confere_o_formato():
    """o gerenciador de dispositivos de verdade (Windows) ou nada; cada link com a geração e as pistas, inteiros ou null"""
    import os, pytest
    if os.name != 'nt': pytest.skip('cfgmgr32 é do Windows')
    from hw_ai_probe.inventario import windows
    links = windows.links_pcie()
    assert isinstance(links, dict)
    for pnp, l in links.items():
        assert pnp.startswith('PCI\\') and set(l) == {'generation', 'lane_count', 'max_generation', 'max_lane_count'}
        assert all(v is None or (isinstance(v, int) and v > 0) for v in l.values())
