"""Num sandbox, o PowerShell/CIM voltou vazio e o inventário degradou em
silêncio (a CPU virou desconhecida, a NPU sumiu, discos vazios). O inventário diz agora quais fontes falharam, com o problema e a dica."""
import json
from hw_ai_probe import inventario
from hw_ai_probe.inventario import backends, comum
from test_inv_levantar import ctx_falso


def _fontes(inv): return {w['source'] for w in inv['warnings']}


def test_sem_falha_nao_ha_aviso():
    inv = inventario.levantar(ctx_falso())
    assert inv['warnings'] == []


def test_cim_que_nao_responde_vira_aviso_com_dica():
    c = ctx_falso(); antes = c.roda
    c.roda = lambda cmd, timeout=60: None if cmd[0] == 'powershell' else antes(cmd, timeout)
    inv = inventario.levantar(c)
    w = {x['source']: x for x in inv['warnings']}
    assert 'cim' in w and 'hint' in w['cim'] and 'WMI' in w['cim']['hint']
    assert 'memory' in set(w) and 'cpu' not in set(w)                  # a memória avisa; a CPU vem do registro (não depende mais do CIM)
    json.dumps(inv)


def test_secao_vazia_do_cim_vira_aviso():
    from test_inv_windows import PS
    ps = json.loads(json.dumps(PS)); ps['gpu'] = []; ps['disks'] = []; ps['disks_win32'] = []
    c = ctx_falso(); antes = c.roda; c.dxgi = lambda: []                 # sem GPU no CIM nem no DXGI
    c.roda = lambda cmd, timeout=60: json.dumps(ps) if cmd[0] == 'powershell' else antes(cmd, timeout)
    assert {'cim.gpu', 'cim.disks'} <= _fontes(inventario.levantar(c))


def test_dxgi_dxcore_e_plugin_que_quebram_viram_aviso(monkeypatch):
    def quebra(): raise OSError('sem acesso')
    c = ctx_falso(); c.dxgi = quebra; c.dxcore = quebra
    def detectar(ctx): raise RuntimeError('plugin quebrou')
    falso = type('M', (), {'NOME': 'falso', 'detectar': staticmethod(detectar)})
    original = backends.descobrir
    monkeypatch.setattr(backends, 'descobrir', lambda: original() + [('falso', falso)])
    assert {'dxgi', 'dxcore', 'backend falso'} <= _fontes(inventario.levantar(c))


def test_get_devices_mostra_os_avisos_na_saida_de_erro_sem_mudar_o_json(capsys):
    from hw_ai_probe import __main__ as main
    inv = {'devices': [comum.dispositivo('cpu', name='x')], 'warnings': [{'source': 'cim', 'problem': 'no answer', 'hint': 'run outside a sandbox'}]}
    cod = main.console(levantar=lambda: inv).rodar(['get', 'devices', '-o', 'json']); o = capsys.readouterr()
    assert cod == 0 and json.loads(o.out)[0]['name'] == 'x' and 'warning: cim: no answer' in o.err and 'run outside a sandbox' in o.err


# ---------------- sem o CIM, o que as outras fontes do sistema já sabem ----------------
DXGI = [{'index': 0, 'name': 'Fake Graphics', 'vendor_id': '8086', 'device_id': '7d55', 'dedicated_mb': 128, 'shared_mb': 16000, 'software': False, 'luid': '0x0_0xb'},
        {'index': 1, 'name': 'Fake Discrete 8G', 'vendor_id': '10de', 'device_id': '28a0', 'dedicated_mb': 8188, 'shared_mb': 16000, 'software': False, 'luid': '0x0_0xa'},
        {'index': 2, 'name': 'Microsoft Basic Render Driver', 'vendor_id': '1414', 'device_id': '008c', 'dedicated_mb': 0, 'shared_mb': 16000, 'software': True, 'luid': '0x0_0xs'}]
DXCORE = [{'luid': '0x0_0xa', 'name': 'Fake Discrete 8G', 'integrated': False, 'hardware': True},
          {'luid': '0x0_0xb', 'name': 'Fake Graphics', 'integrated': True, 'hardware': True},
          {'luid': '0x0_0xs', 'name': 'Microsoft Basic Render Driver', 'integrated': False, 'hardware': False},
          {'luid': '0x0_0xc', 'name': 'Fake AI Boost', 'integrated': None, 'hardware': True}]


def _sem_cim():
    c = ctx_falso(); antes = c.roda
    c.roda = lambda cmd, timeout=60: None if cmd[0] == 'powershell' else antes(cmd, timeout)
    c.dxgi = lambda: DXGI; c.dxcore = lambda: DXCORE
    c.registro = lambda chave, valor: 'Fake CPU Ultra 7' if valor == 'ProcessorNameString' else None
    return c


def test_sem_o_cim_a_cpu_vem_do_registro_com_as_instrucoes():
    cpu = next(d for d in inventario.levantar(_sem_cim())['devices'] if d['type'] == 'cpu')
    assert cpu['name'] == 'Fake CPU Ultra 7' and cpu['identified'] is True and cpu['instructions'] == ['sse', 'avx2']


def test_sem_o_cim_as_gpus_vem_do_dxgi_e_a_npu_do_dxcore():
    inv = inventario.levantar(_sem_cim())
    gpus = {d['name']: d for d in inv['devices'] if d['type'] == 'gpu'}
    assert set(gpus) == {'Fake Graphics', 'Fake Discrete 8G'}                          # o software fica fora
    assert gpus['Fake Discrete 8G']['memory_mb'] == 8188 and gpus['Fake Discrete 8G']['model'] == 'pci:10de:28a0'
    assert gpus['Fake Graphics']['shared_memory'] is True
    npus = [d for d in inv['devices'] if d['type'] == 'npu']
    assert [n['name'] for n in npus] == ['Fake AI Boost'] and npus[0]['identified'] is True and npus[0]['raw']['luid'] == '0x0_0xc'


def test_com_o_cim_a_npu_do_dxcore_nao_duplica():
    """o CIM chama de 'Fake(R) AI Boost' e o DXCore de 'Fake AI Boost': é a mesma NPU"""
    c = ctx_falso(); c.dxgi = lambda: DXGI; c.dxcore = lambda: DXCORE
    npus = [d for d in inventario.levantar(c)['devices'] if d['type'] == 'npu']
    assert len([n for n in npus if 'AI Boost' in n['name']]) == 1


def test_sem_o_cim_a_memoria_total_vem_da_api_direta():
    """o tamanho da RAM tem leitura direta (a mesma do get usage): sem o CIM, ele não some"""
    c = _sem_cim(); c.memoria = lambda: {'memory_mb': 32213, 'memory_available_mb': 9000}
    inv = inventario.levantar(c)
    assert inv['memory']['memory_mb'] == 32213 and 'memory' not in _fontes(inv) and 'cim' in _fontes(inv)


def test_o_coletor_e_os_plugins_rodam_ao_mesmo_tempo(monkeypatch):
    """o coletor (PowerShell) e cada plugin (nvidia-smi, outro Python…) esperam programas de fora: em fila somavam ~16 s"""
    import threading
    from hw_ai_probe.inventario import windows
    coletor_comecou, plugin_comecou, viu = threading.Event(), threading.Event(), {}
    original = windows.coletar
    def coletar(ctx):
        coletor_comecou.set(); viu['coletor'] = plugin_comecou.wait(3); return original(ctx)
    def detectar(ctx):
        plugin_comecou.set(); viu['plugin'] = coletor_comecou.wait(3); return None
    monkeypatch.setattr(windows, 'coletar', coletar)
    monkeypatch.setattr(backends, 'descobrir', lambda: [('lento', type('M', (), {'detectar': staticmethod(detectar)}))])
    inventario.levantar(ctx_falso())
    assert viu == {'coletor': True, 'plugin': True}


# ---------------- bordas das fontes do sistema ----------------
def test_npu_do_cim_com_outro_nome_no_dxcore_nao_duplica():
    """o CIM diz 'NPU Compute Accelerator Device', o DXCore diz 'Fake AI Boost': é a mesma placa (sem o casamento, viravam duas)"""
    from test_inv_windows import PS
    ps = json.loads(json.dumps(PS)); ps['accel'] = [{'Name': 'NPU Compute Accelerator Device', 'Manufacturer': 'Fake', 'PNPClass': 'ComputeAccelerator',
                                                    'PNPDeviceID': 'PCI\\VEN_8086&DEV_7D1D'}]
    c = _sem_cim(); antes = ctx_falso().roda
    c.roda = lambda cmd, timeout=60: json.dumps(ps) if cmd[0] == 'powershell' else antes(cmd, timeout)
    npus = [d for d in inventario.levantar(c)['devices'] if d['type'] == 'npu']
    assert [n['name'] for n in npus] == ['NPU Compute Accelerator Device']


def test_dxgi_que_volta_vazio_vira_aviso():
    """todo Windows lista ao menos o adaptador de software no DXGI: vazio é falha calada"""
    c = ctx_falso(); c.dxgi = lambda: []
    assert 'dxgi' in _fontes(inventario.levantar(c))


def test_secao_do_cim_que_outra_fonte_cobriu_nao_avisa():
    """sem o tamanho da memória no CIM, a API direta preenche; sem as GPUs no CIM, o DXGI lista: o aviso contradizia o resultado"""
    from test_inv_windows import PS
    ps = json.loads(json.dumps(PS)); ps['mem_total'] = None; ps['mem_modules'] = []; ps['gpu'] = []
    c = _sem_cim(); antes = ctx_falso().roda
    c.roda = lambda cmd, timeout=60: json.dumps(ps) if cmd[0] == 'powershell' else antes(cmd, timeout)
    c.memoria = lambda: {'memory_mb': 32000}
    inv = inventario.levantar(c)
    assert inv['memory']['memory_mb'] == 32000 and not {'cim.memory', 'cim.gpu', 'memory'} & _fontes(inv)


def test_os_avisos_saem_em_ordem_estavel():
    """os coletores rodam em threads: a ordem dos avisos não pode depender de quem termina antes"""
    def quebra(): raise OSError('x')
    c = ctx_falso(); c.dxgi = quebra; c.dxcore = quebra
    fontes = [w['source'] for w in inventario.levantar(c)['warnings']]
    assert fontes == sorted(fontes)
