"""Regressões de defeitos do inventário e do console (cada teste falha sem a correção)."""
import json, os, sys, types

import pytest

from hw_ai_probe import sentinel as s, usage
from hw_ai_probe.inventory import common, windows
from hw_ai_probe.inventory.backends import directml
from hw_ai_probe.inventory.common import dispositivo

import test_inv_windows as tw


# ---------------- 3. a GPU integrada pelo DXCore (o sinal do sistema), a régua dos 512 MB só sem ele ----------------
def _ctx_windows(gpus, dxgi, dxcore):
    c = tw.ctx(dict(tw.PS, gpu=gpus, gpu_mem=[])); c.dxgi = lambda: dxgi; c.dxcore = lambda: dxcore; return c


def test_apu_com_memoria_reservada_e_integrada_pelo_dxcore_e_nao_passa_na_frente():
    gpus = [{'Name': 'Fake APU', 'AdapterCompatibility': 'V', 'DriverVersion': '1', 'AdapterRAM': 4294967295, 'PNPDeviceID': 'PCI\\VEN_1002&DEV_1111&X'},
            {'Name': 'Fake Discrete 4G', 'AdapterCompatibility': 'V', 'DriverVersion': '1', 'AdapterRAM': 4294967295, 'PNPDeviceID': 'PCI\\VEN_10DE&DEV_2222&X'}]
    dxgi = [{'index': 0, 'name': 'Fake APU', 'vendor_id': '1002', 'device_id': '1111', 'dedicated_mb': 4096, 'shared_mb': 16000, 'software': False, 'luid': 'l1'},
            {'index': 1, 'name': 'Fake Discrete 4G', 'vendor_id': '10de', 'device_id': '2222', 'dedicated_mb': 4000, 'shared_mb': 16000, 'software': False, 'luid': 'l2'}]
    dxcore = [{'luid': 'l1', 'name': 'Fake APU', 'integrated': True, 'hardware': True}, {'luid': 'l2', 'name': 'Fake Discrete 4G', 'integrated': False, 'hardware': True}]
    devs = windows.coletar(_ctx_windows(gpus, dxgi, dxcore))['devices']; common.atribuir_ids(devs)
    g = {d['name']: d for d in devs if d['type'] == 'gpu'}
    assert g['Fake APU']['shared_memory'] is True and g['Fake Discrete 4G']['id'] == 'gpu.0'


def test_duas_gpus_iguais_cada_uma_com_o_seu_indice_dxgi():
    igual = {'Name': 'Twin', 'AdapterCompatibility': 'V', 'DriverVersion': '1', 'AdapterRAM': 4294967295, 'PNPDeviceID': 'PCI\\VEN_10DE&DEV_2222&X'}
    dxgi = [{'index': i, 'name': 'Twin', 'vendor_id': '10de', 'device_id': '2222', 'dedicated_mb': 8000, 'shared_mb': 1, 'software': False, 'luid': f'l{i}'}
            for i in (0, 1)]
    devs = windows.coletar(_ctx_windows([igual, dict(igual)], dxgi, []))['devices']
    assert sorted(d['raw']['dxgi_index'] for d in devs if d['type'] == 'gpu') == [0, 1]


# ---------------- 4. o achado do DirectML casa pelo modelo (ids PCI), não cria GPU fantasma ----------------
def test_achado_casa_pelo_modelo_mesmo_com_nome_diferente():
    devs = [dispositivo('gpu', name='Fake Discrete (WMI name)', model='pci:10de:2222')]
    common.integrar(devs, [{'type': 'gpu', 'name': 'Fake Discrete DXGI name', 'model': 'pci:10de:2222', 'backend': {'name': 'directml', 'index': 1}}])
    assert len(devs) == 1 and devs[0]['backends'] == [{'name': 'directml', 'index': 1}]


def test_directml_leva_o_modelo_de_cada_adaptador():
    ort = types.SimpleNamespace(get_available_providers=lambda: ['DmlExecutionProvider'])
    c = common.Ctx(sistema='Windows', roda=lambda c, timeout=60: None, importar=lambda n: ort if n == 'onnxruntime' else None, achar=lambda n: None, config={})
    c.dxgi = lambda: [{'index': 0, 'name': 'G', 'vendor_id': '10de', 'device_id': '2222', 'software': False}]
    assert directml.detectar(c) == [{'type': 'gpu', 'name': 'G', 'model': 'pci:10de:2222', 'backend': {'name': 'directml', 'index': 0}}]


# ---------------- 5. o backend noutro Python pela CAPACIDADE, não só pelo nome do módulo ----------------
def test_onnxruntime_sem_directml_aqui_procura_noutro_python(tmp_path):
    for amb in ('a_cpu', 'b_dml'):
        p = tmp_path / amb / 'Scripts' / 'python.exe'; p.parent.mkdir(parents=True); p.write_text('')
    py_dml = str(tmp_path / 'b_dml' / 'Scripts' / 'python.exe')
    def roda(cmd, timeout=60):
        if cmd[3] == common.SONDA: return json.dumps({m: True for m in cmd[4:]})        # [py, '-I', '-c', SONDA, módulos…]                  # os dois ambientes têm o módulo
        return json.dumps(['DmlExecutionProvider'] if cmd[0] == py_dml else ['CPUExecutionProvider'])
    ort_cpu = types.SimpleNamespace(get_available_providers=lambda: ['CPUExecutionProvider'])
    c = common.Ctx(sistema='Windows', roda=roda, importar=lambda n: ort_cpu if n == 'onnxruntime' else None, achar=lambda n: None,
                  config={'python_search': [str(tmp_path)]})
    c.dxgi = lambda: [{'index': 0, 'name': 'G', 'vendor_id': '10de', 'device_id': '2222', 'software': False}]
    assert directml.detectar(c)[0]['backend'] == {'name': 'directml', 'index': 0}


def test_os_modulos_sondados_vem_dos_plugins():
    assert {'openvino', 'onnxruntime'} <= set(common.modulos_sondados())


# ---------------- 6. os ids do get usage contam todos os adaptadores, não só os que têm contador ----------------
def test_ids_do_uso_iguais_aos_do_inventario_mesmo_sem_contador():
    dxgi = [{'index': 0, 'name': 'Pequena', 'luid': 'l1', 'dedicated_mb': 4000, 'shared_mb': 1, 'software': False},
            {'index': 1, 'name': 'Grande', 'luid': 'l2', 'dedicated_mb': 12000, 'shared_mb': 1, 'software': False}]
    adapt = {'l1': {'utilization_pct': 5.0, 'memory_used_mb': 1, 'shared_memory_used_mb': 0, 'neural': False},
             'l3': {'utilization_pct': 1.0, 'memory_used_mb': 0, 'shared_memory_used_mb': 2, 'neural': True}}
    d = usage.dispositivos(adapt, dxgi, [{'luid': 'l3', 'name': 'Fake NPU', 'integrated': False, 'hardware': True}])
    assert [(x['device'], x['name'], x['utilization_pct']) for x in d] == [('gpu.0', 'Grande', None), ('gpu.1', 'Pequena', 5.0), ('npu.0', 'Fake NPU', 1.0)]   # sem contador: não se sabe


# ---------------- 7. 'lost' não vence batimento recente; pid reaproveitado não engana ----------------
def test_batimento_recente_segura_o_lost(tmp_path):
    log = str(tmp_path / 'r.jsonl')
    s._gravar(log, {'event_at': '2026-12-11T10:00:00+00:00', 'run': 'r', 'event': 'start', 'pid': 1})
    s._gravar(log, {'event_at': '2026-12-11T10:04:50+00:00', 'run': 'r', 'event': 'heartbeat'})
    r = s.saude(log, agora=s._t('2026-12-11T10:05:00+00:00'), vivo=lambda pid, inicio=None: False)[0]
    assert r['status'] == 'running'                                         # 10 s atrás: os netos ainda escrevem


def test_pid_reaproveitado_nao_e_o_mesmo_processo(tmp_path):
    log = str(tmp_path / 'r.jsonl')
    s._gravar(log, {'event_at': '2026-12-11T10:00:00Z', 'run': 'r', 'event': 'start', 'pid': 7, 'pid_started_at': '1970-01-01T00:16:40Z'})
    visto = []
    s.saude(log, agora=s._t('2026-12-11T10:05:00+00:00'), vivo=lambda pid, inicio=None: visto.append((pid, inicio)) or True)
    assert visto == [(7, 1000.0)]


def test_processo_vivo_confere_a_hora_em_que_o_processo_nasceu():
    inicio = s.inicio_do_processo(os.getpid())
    assert inicio and s.processo_vivo(os.getpid(), inicio) is True and s.processo_vivo(os.getpid(), inicio - 3600) is False


def test_o_inicio_grava_a_hora_do_processo(tmp_path):
    log = str(tmp_path / 'r.jsonl')
    with s.Execucao(log, 'a'): pass
    assert s._t(s.eventos(log)[0]['pid_started_at']) == pytest.approx(s.inicio_do_processo(os.getpid()), abs=1)


# ---------------- 9. erros do console sem a pasta do usuário ----------------
def test_erro_do_console_nao_mostra_a_pasta_do_usuario(capsys, tmp_path, monkeypatch):
    from hw_ai_probe import __main__ as main
    casa = os.path.expanduser('~'); monkeypatch.setenv('HW_AI_PROBE_CONFIG', str(tmp_path / 'c.json'))
    cod = main.console(levantar=lambda: {}).rodar(['set', 'backend-python', 'openvino', os.path.join(casa, 'nao', 'python.exe')])
    err = capsys.readouterr().err
    assert cod == 2 and 'python not found' in err and casa.lower() not in err.lower()


# ---------------- 10. set python-search --add não apaga as pastas que já estavam ----------------
def test_python_search_add_soma_sem_repetir(capsys, tmp_path, monkeypatch):
    from hw_ai_probe import __main__ as main
    monkeypatch.setenv('HW_AI_PROBE_CONFIG', str(tmp_path / 'c.json'))
    a, b = tmp_path / 'a', tmp_path / 'b'; a.mkdir(); b.mkdir()
    con = main.console(levantar=lambda: {})
    con.rodar(['set', 'python-search', str(a)]); con.rodar(['set', 'python-search', str(b), '--add']); con.rodar(['set', 'python-search', str(a), '--add'])
    assert common.ler_config()['python_search'] == [str(a), str(b)]
