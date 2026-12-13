"""Windows: inventário a partir de uma saída FALSA de PowerShell/CIM (nada do hardware desta máquina)."""
import json, os

from hw_ai_probe.inventory import common, windows

PS = {
    'gpu': [{'Name': 'Fake Graphics', 'AdapterCompatibility': 'FakeVendor', 'DriverVersion': '1.2.3', 'AdapterRAM': 4294967295,
             'PNPDeviceID': 'PCI\\VEN_8086&DEV_7D55&SUBSYS_1&REV_08\\3&1'},
            {'Name': 'Fake Discrete 8G', 'AdapterCompatibility': 'OtherVendor', 'DriverVersion': '9.9', 'AdapterRAM': 4294967295,
             'PNPDeviceID': 'PCI\\VEN_10DE&DEV_28A0&SUBSYS_2&REV_A1\\4&2'}],
    'gpu_mem': [{'name': 'Fake Discrete 8G', 'mem': 8589934592}],
    'accel': [{'Name': 'Fake Neural Unit', 'Manufacturer': 'FakeVendor', 'PNPClass': 'ComputeAccelerator', 'PNPDeviceID': 'ROOT\\X\\0'},
              {'Name': 'Mystery Thing', 'Manufacturer': 'Mfg', 'PNPClass': 'ComputeAccelerator', 'PNPDeviceID': 'ACPI\\Y'},
              {'Name': 'Fake(R) AI Boost', 'Manufacturer': 'Fake Corporation', 'PNPClass': 'ComputeAccelerator',
               'PNPDeviceID': 'PCI\\VEN_8086&DEV_7D1D&SUBSYS_3&REV_04\\3&9'}],
    'mem_total': 33000000000,
    'mem_modules': [{'Capacity': 17179869184, 'Speed': 5600, 'ConfiguredClockSpeed': 5600, 'SMBIOSMemoryType': 34},
                    {'Capacity': 17179869184, 'Speed': 5600, 'ConfiguredClockSpeed': 5200, 'SMBIOSMemoryType': 34}],
    'disks': [{'FriendlyName': 'Fake SSD 1TB', 'Size': 1000204886016, 'MediaType': 4, 'BusType': 17},
              {'FriendlyName': 'Fake HDD', 'Size': 2000398934016, 'MediaType': 3, 'BusType': 11},
              {'FriendlyName': 'Fake Thing', 'Size': 1000000000, 'MediaType': 0, 'BusType': 99}],
    'disks_win32': [], 'audio': [{'Name': 'Fake Audio', 'Manufacturer': 'FakeVendor'}],
}


# o processador e os drivers dos aceleradores vêm do registro (rápido), não do CIM (1,3 s + 2,7 s nesta máquina)
CPU = r'HARDWARE\DESCRIPTION\System\CentralProcessor\0'
ENUM, CLASSE = r'SYSTEM\CurrentControlSet\Enum', r'SYSTEM\CurrentControlSet\Control\Class'
REG = {(CPU, 'ProcessorNameString'): 'Fake CPU 9000 ', (CPU, 'VendorIdentifier'): 'FakeVendor', (CPU, 'Identifier'): 'Family 6 Model 1 Stepping 2',
       (CPU, '~MHz'): 3000,
       (ENUM + '\\PCI\\VEN_8086&DEV_7D1D&SUBSYS_3&REV_04\\3&9', 'Driver'): '{fake}\\0003',
       (CLASSE + '\\{fake}\\0003', 'DriverVersion'): '32.0.100.3104', (CLASSE + '\\{fake}\\0003', 'ProviderName'): 'Fake Corporation',
       (ENUM + '\\ACPI\\Y', 'Driver'): '{fake}\\0004', (CLASSE + '\\{fake}\\0004', 'DriverVersion'): '1.0.0.1',
       (CLASSE + '\\{fake}\\0004', 'ProviderName'): 'Mfg'}


def registro_falso(chave, valor): return REG.get((chave, valor))


def ctx(dado=PS):
    cmds = []
    def roda(cmd, timeout=60):
        cmds.append(cmd); return None if dado is None else json.dumps(dado)
    c = common.Ctx(sistema='Windows', roda=roda, instrucoes_windows=lambda: ['sse', 'sse2', 'avx', 'avx2'], registro=registro_falso,
                  nucleos=lambda: 6)
    c.cmds = cmds; return c


def test_chama_powershell_sem_perfil_com_cim():
    c = ctx(); windows.coletar(c)
    assert c.cmds[0][:3] == ['powershell', '-NoProfile', '-Command'] and 'Get-CimInstance' in c.cmds[0][3] and 'ConvertTo-Json' in c.cmds[0][3]


def test_cpu():
    cpu = windows.coletar(ctx())['devices'][0]
    assert cpu['type'] == 'cpu' and cpu['name'] == 'Fake CPU 9000' and cpu['vendor'] == 'FakeVendor' and cpu['model'] == 'Family 6 Model 1 Stepping 2'
    assert cpu['instructions'] == ['sse', 'sse2', 'avx', 'avx2'] and cpu['raw']['core_count'] == 6 and cpu['raw']['thread_count'] == os.cpu_count()
    assert cpu['raw']['base_clock_mhz'] == 3000 and cpu['identified'] is True
    assert 'fp32' in cpu['precisions']


def test_gpus_memoria_do_registro_e_adapterram_truncado_vira_nulo():
    gpus = [d for d in windows.coletar(ctx())['devices'] if d['type'] == 'gpu']
    assert [g['name'] for g in gpus] == ['Fake Graphics', 'Fake Discrete 8G']
    assert gpus[0]['memory_mb'] is None and gpus[1]['memory_mb'] == 8192
    assert gpus[1]['driver_version'] == '9.9' and gpus[1]['vendor'] == 'OtherVendor' and gpus[1]['model'] == 'pci:10de:28a0'


def test_aceleradores_sao_identificados_pela_classe_do_sistema_com_driver_e_modelo():
    """o sistema já classifica o dispositivo como acelerador (ComputeAccelerator/NeuralProcessor): identificado, qualquer nome
    (o Intel AI Boost saía 'known: false' porque o nome não diz 'npu'); driver e modelo pela lista de drivers do Windows"""
    npus = [d for d in windows.coletar(ctx())['devices'] if d['type'] == 'npu']
    assert [n['name'] for n in npus] == ['Fake Neural Unit', 'Mystery Thing', 'Fake(R) AI Boost'] and all(n['identified'] for n in npus)
    boost = npus[2]
    assert boost['driver_version'] == '32.0.100.3104' and boost['model'] == 'pci:8086:7d1d' and boost['vendor'] == 'Fake Corporation'
    assert npus[1]['driver_version'] == '1.0.0.1' and npus[1]['model'] is None and npus[1]['raw']['pnp_class'] == 'ComputeAccelerator'
    assert 'Win32_PnPSignedDriver' not in windows.SCRIPT and 'Win32_Processor' not in windows.SCRIPT   # os dois mais caros


def test_memoria_discos_audio():
    r = windows.coletar(ctx())
    assert r['memory']['memory_mb'] == round(33000000000 / 1048576)
    assert r['memory']['modules'] == [{'memory_mb': 16384, 'speed_mhz': 5600, 'type': 'DDR5'}] * 2
    assert r['disks'] == [{'model': 'Fake SSD 1TB', 'size_gb': 1000.2, 'type': 'ssd', 'bus': 'nvme'},
                          {'model': 'Fake HDD', 'size_gb': 2000.4, 'type': 'hdd', 'bus': 'sata'},
                          {'model': 'Fake Thing', 'size_gb': 1.0, 'type': 'unknown', 'bus': 'unknown'}]
    assert r['audio'] == [{'name': 'Fake Audio', 'vendor': 'FakeVendor'}]


def test_disco_cai_para_win32_quando_o_modulo_de_armazenamento_nao_respondeu():
    d = dict(PS, disks=[], disks_win32=[{'Model': 'Old Disk', 'Size': 500107862016, 'InterfaceType': 'IDE', 'MediaType': 'Fixed hard disk media'}])
    assert windows.coletar(ctx(d))['disks'] == [{'model': 'Old Disk', 'size_gb': 500.1, 'type': 'unknown', 'bus': 'ide'}]


def test_objetos_unicos_do_json_viram_lista():
    d = dict(PS, audio=PS['audio'][0])
    r = windows.coletar(ctx(d))
    assert r['devices'][0]['type'] == 'cpu' and len(r['audio']) == 1


def test_se_o_powershell_falha_nao_quebra():
    r = windows.coletar(ctx(None))
    assert r['memory'] == {'memory_mb': None, 'modules': []} and r['disks'] == [] and r['audio'] == [] and r['devices'][0]['type'] == 'cpu'


# ---------------- o DXGI diz a memória dedicada e a compartilhada de cada GPU (e a ordem do DirectML) ----------------
DXGI = [{'index': 0, 'name': 'Fake Graphics', 'vendor_id': '8086', 'device_id': '7d55', 'dedicated_mb': 128, 'shared_mb': 18361, 'software': False},
        {'index': 1, 'name': 'Fake Discrete 8G', 'vendor_id': '10de', 'device_id': '28a0', 'dedicated_mb': 7956, 'shared_mb': 18361, 'software': False},
        {'index': 2, 'name': 'Basic Render', 'vendor_id': '1414', 'device_id': '008c', 'dedicated_mb': 0, 'shared_mb': 18361, 'software': True}]


def test_a_gpu_integrada_e_compartilhada_pelo_dxgi_sem_plugin_nenhum():
    """sem o DXGI, os 18 GB compartilhados de uma iGPU passavam na frente da VRAM da GPU dedicada (ninguém marcava shared_memory)"""
    c = ctx(); c.dxgi = lambda: DXGI
    g = {d['name']: d for d in windows.coletar(c)['devices'] if d['type'] == 'gpu'}
    assert g['Fake Graphics']['shared_memory'] is True and g['Fake Graphics']['raw']['dxgi_index'] == 0
    assert g['Fake Discrete 8G']['shared_memory'] is False and g['Fake Discrete 8G']['memory_mb'] == 8192 and g['Fake Discrete 8G']['raw']['dxgi_index'] == 1
    devs = windows.coletar(c)['devices']; common.atribuir_ids(devs)
    assert {d['id']: d['name'] for d in devs if d['type'] == 'gpu'} == {'gpu.0': 'Fake Discrete 8G', 'gpu.1': 'Fake Graphics'}


def test_sem_dxgi_a_gpu_fica_como_o_sistema_disse():
    g = {d['name']: d for d in windows.coletar(ctx())['devices'] if d['type'] == 'gpu'}
    assert g['Fake Graphics']['shared_memory'] is False and 'dxgi_index' not in g['Fake Graphics']['raw']


def test_a_gpu_tem_o_endereco_pci_pelo_registro():
    """o endereço PCI desempata os ids; no Windows vem do LocationInformation"""
    pnp = 'PCI\\VEN_10DE&DEV_28A0&SUBSYS_2&REV_A1\\4&2'
    npu = 'PCI\\VEN_8086&DEV_7D1D&SUBSYS_3&REV_04\\3&9'
    antes = dict(REG); REG[(ENUM + '\\' + pnp, 'LocationInformation')] = 'PCI bus 1, device 0, function 0'
    REG[(ENUM + '\\' + npu, 'LocationInformation')] = '@System32\\drivers\\pci.sys,#65536;PCI bus %1, device %2, function %3;(0,11,0)'
    try: devs = windows.coletar(ctx())['devices']
    finally: REG.clear(); REG.update(antes)
    slots = {d['name']: d['raw'].get('pci_slot') for d in devs}
    assert slots['Fake Discrete 8G'] == '0000:01:00.0' and slots['Fake(R) AI Boost'] == '0000:00:0b.0'   # o formato traduzível do Windows


def test_a_estrutura_do_processador_tem_a_uniao_alinhada_a_8():
    """com c_ubyte*16 a união ficava 4 bytes antes e o cache saía 4 MB no lugar de 24; vale em 32 e em 64 bits"""
    import ctypes
    union = windows.InfoProcessador.uniao
    assert union.offset % 8 == 0 and union.offset == 2 * ctypes.sizeof(ctypes.c_size_t) if ctypes.sizeof(ctypes.c_size_t) == 8 else union.offset == 8
    assert ctypes.sizeof(windows.InfoProcessador) == union.offset + 16


def test_o_cache_sai_dos_bytes_4_a_8_da_uniao():
    import ctypes
    l3 = windows.InfoProcessador(relacao=2); l3.uniao[0] = 3 | (24 * 2 ** 20) << 32          # Level 3, Size 24 MB
    l1 = windows.InfoProcessador(relacao=2); l1.uniao[0] = 1 | (48 * 1024) << 32
    nucleo = windows.InfoProcessador(relacao=0)
    import unittest.mock as m
    with m.patch.object(windows, '_info_processador', lambda: [l1, l3, nucleo]):
        assert windows.cache_maior_mb() == 24.0 and windows.nucleos_fisicos() == 1
