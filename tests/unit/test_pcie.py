"""O link PCIe de cada placa — a geração e as pistas. O máximo no inventário, o atual no
get usage (cai em repouso, por economia de energia). Decide quanto demora carregar um modelo e o quanto sofre o offload. Fontes do
sistema, sem fabricante: no Windows o gerenciador de dispositivos (cfgmgr32), no Linux o /sys. Dados FALSOS aqui."""
import json

from hw_ai_probe import contract, inventory, usage
from hw_ai_probe.inventory import common, linux, windows

PNP_PLACA = 'PCI\\VEN_10DE&DEV_28A0&SUBSYS_2&REV_A1\\4&2'
LINKS = {PNP_PLACA.upper(): {'generation': 4, 'lane_count': 8, 'max_generation': 4, 'max_lane_count': 16}}


def test_windows_o_maximo_vem_do_gerenciador_de_dispositivos():
    from test_inv_windows import ctx
    c = ctx(); c.pcie = lambda: LINKS
    devs = {d['name']: d for d in windows.coletar(c)['devices']}
    assert (devs['Fake Discrete 8G']['max_pcie_generation'], devs['Fake Discrete 8G']['max_pcie_lane_count']) == (4, 16)
    assert devs['Fake Graphics']['max_pcie_generation'] is None                      # a integrada não tem link PCIe


def test_linux_o_maximo_vem_do_sysfs(tmp_path):
    from test_inv_linux import monta, escreve
    c = monta(tmp_path)
    escreve(str(tmp_path), 'sys/class/drm/card1/device/max_link_speed', '16.0 GT/s PCIe\n')
    escreve(str(tmp_path), 'sys/class/drm/card1/device/max_link_width', '8\n')
    g = {d['name']: d for d in linux.coletar(c)['devices'] if d['type'] == 'gpu'}
    assert (g['Fake Discrete 8G']['max_pcie_generation'], g['Fake Discrete 8G']['max_pcie_lane_count']) == (4, 8)
    assert g['Fake iGPU']['max_pcie_generation'] is None


def test_a_velocidade_vira_a_geracao():
    assert [linux.geracao_pcie(t) for t in ('2.5 GT/s PCIe', '5.0 GT/s', '8.0 GT/s PCIe', '16.0 GT/s PCIe', '32.0 GT/s PCIe', '64.0 GT/s PCIe',
                                            'Unknown', '')] == [1, 2, 3, 4, 5, 6, None, None]


def test_get_usage_no_windows_traz_o_link_atual(monkeypatch):
    monkeypatch.setattr(usage, '_memoria', lambda: {'memory_mb': 1, 'memory_available_mb': 1})
    dxgi = [{'index': 0, 'name': 'Fake Discrete 8G', 'vendor_id': '10de', 'device_id': '28a0', 'luid': '0x0_0xa1', 'dedicated_mb': 8188,
             'shared_mb': 1, 'software': False},
            {'index': 1, 'name': 'Fake iGPU', 'vendor_id': '8086', 'device_id': '7d55', 'luid': '0x0_0xb2', 'dedicated_mb': 128,
             'shared_mb': 1, 'software': False}]
    r = {x['device']: x for x in usage.ler(contadores=lambda: [], dxgi=lambda: dxgi, sistema='Windows', leituras=lambda: [], pcie=lambda: LINKS)}
    assert (r['gpu.0']['pcie_generation'], r['gpu.0']['pcie_lane_count']) == (4, 8) and r['gpu.1']['pcie_generation'] is None
    assert r['memory']['pcie_generation'] is None and contract.validar(list(r.values()), 'get usage') == []


def test_duas_placas_iguais_nao_ganham_o_link_da_outra(monkeypatch):
    """sem como saber qual é qual pelo fabricante e modelo, o link atual fica desconhecido (null), em vez de talvez errado"""
    monkeypatch.setattr(usage, '_memoria', lambda: {'memory_mb': 1, 'memory_available_mb': 1})
    gemea = {'vendor_id': '10de', 'device_id': '28a0', 'dedicated_mb': 8188, 'shared_mb': 1, 'software': False, 'name': 'Twin'}
    dxgi = [{**gemea, 'index': 0, 'luid': '0x0_0xa1'}, {**gemea, 'index': 1, 'luid': '0x0_0xa2'}]
    links = {PNP_PLACA.upper(): LINKS[PNP_PLACA.upper()], 'PCI\\VEN_10DE&DEV_28A0&SUBSYS_2&REV_A1\\4&3': LINKS[PNP_PLACA.upper()]}
    r = [x for x in usage.ler(contadores=lambda: [], dxgi=lambda: dxgi, sistema='Windows', leituras=lambda: [], pcie=lambda: links)
         if x['device'].startswith('gpu')]
    assert all(x['pcie_generation'] is None for x in r)


def test_get_usage_no_linux_le_o_link_atual_pelo_endereco():
    arquivos = {'sys/bus/pci/devices/0000:01:00.0/current_link_speed': '2.5 GT/s PCIe\n',
                'sys/bus/pci/devices/0000:01:00.0/current_link_width': '1\n'}               # ':' não vale em nome de pasta no Windows
    placa = common.dispositivo('gpu', id='gpu.0', name='Fake', raw={'pci_slot': '0000:01:00.0'})
    r = {x['device']: x for x in usage.ler(sistema='Linux', inventory=lambda: {'devices': [placa]}, leituras=lambda: [], cpu=lambda: {},
                                         ler_sys=arquivos.get)}
    assert (r['gpu.0']['pcie_generation'], r['gpu.0']['pcie_lane_count']) == (1, 1)        # a placa em repouso, ou num slot x1
