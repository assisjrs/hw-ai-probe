"""levantar(): esquema, integração, privacidade e o único teste de fumaça com o hardware de verdade (só o formato)."""
import json, os, re

from hw_ai_probe import inventario
from hw_ai_probe.inventario import comum, windows
from test_inv_windows import PS, registro_falso

RAIZ = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'hw_ai_probe')


def ctx_falso():
    def roda(cmd, timeout=60):
        if cmd[0] == 'powershell': return json.dumps(PS)
        if cmd[0].endswith('nvidia-smi'): return '0, Fake Discrete 8G, 8188, 555.10, 8.9\n'
        return None
    return comum.Ctx(sistema='Windows', roda=roda, achar=lambda n: 'C:/x/' + n if n == 'nvidia-smi' else None, importar=lambda n: None,
                     instrucoes_windows=lambda: ['sse', 'avx2'], usuario='fulano', host='pc-fake', home='C:\\Users\\fulano',
                     registro=registro_falso, nucleos=lambda: 6)


def test_esquema_e_integracao_do_plugin_nos_dispositivos_do_sistema():
    inv = inventario.levantar(ctx_falso())
    assert inv['schema'] == 'hw-ai-probe/inventory/v3' and set(inv['os']) == {'system', 'release', 'machine'} and inv['os']['system'] == 'Windows'
    assert set(inv) == {'schema', 'os', 'devices', 'memory', 'disks', 'audio', 'warnings'}
    por = {d['id']: d for d in inv['devices']}
    assert por['gpu.0']['name'] == 'Fake Discrete 8G' and por['gpu.0']['memory_mb'] == 8192 and por['gpu.0']['backends'] == [{'name': 'cuda', 'index': 0}]
    assert por['gpu.1']['name'] == 'Fake Graphics' and por['cpu.0']['type'] == 'cpu' and all(d['identified'] for d in inv['devices'] if d['type'] == 'npu')
    json.dumps(inv)                                                                       # JSON-ável


def test_sem_plugins_o_inventario_sai_igual_sem_backends():
    c = ctx_falso(); c.achar = lambda n: None
    inv = inventario.levantar(c)
    assert all(d['backends'] == [] for d in inv['devices']) and len(inv['devices']) == 6


def test_saida_sem_usuario_nem_computador():
    c = ctx_falso()
    ps = json.loads(json.dumps(PS)); ps['audio'][0]['Name'] = 'C:\\Users\\fulano\\x no pc-fake'
    c.roda = lambda cmd, timeout=60: json.dumps(ps) if cmd[0] == 'powershell' else None
    texto = json.dumps(inventario.levantar(c))
    assert 'fulano' not in texto and 'pc-fake' not in texto and '~' in texto


def test_sistema_sem_coletor_ainda_devolve_o_esquema():
    inv = inventario.levantar(comum.Ctx(sistema='Plan9', roda=lambda c, timeout=60: None, achar=lambda n: None, importar=lambda n: None))
    assert inv['devices'][0]['type'] == 'cpu' and inv['disks'] == []
