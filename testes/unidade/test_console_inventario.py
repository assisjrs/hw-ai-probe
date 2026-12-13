"""Console de inventário e benchmarks (inventário FALSO injetado)."""
import json, os

from hw_ai_probe import __main__ as main
from hw_ai_probe.inventario.comum import dispositivo

INV = {'schema': 'hw-ai-probe/inventory/v3', 'os': {'system': 'Windows', 'release': '11', 'machine': 'AMD64'},
       'devices': [dispositivo('gpu', id='gpu.0', name='Fake Discrete 8G', vendor='V', memory_mb=8192, backends=[{'name': 'cuda', 'index': 0}, {'name': 'openvino', 'device': 'GPU.1'}]),
                   dispositivo('cpu', id='cpu.0', name='Fake CPU')],
       'memory': {'memory_mb': 1, 'modules': []}, 'disks': [], 'audio': []}


def roda(capsys, *argv):
    cod = main.console(levantar=lambda: INV).rodar(list(argv)); o = capsys.readouterr(); return cod, o.out, o.err


def test_get_devices_tabela_padrao_e_wide(capsys):
    cod, out, _ = roda(capsys, 'get', 'devices')
    assert cod == 0 and out.split('\n')[0].split() == ['ID', 'TYPE', 'NAME', 'MEMORY_MB', 'BACKENDS']
    assert 'cuda:0, openvino:GPU.1' in out
    cod, out, _ = roda(capsys, 'get', 'devices', '-o', 'wide')
    assert 'DRIVER_VERSION' in out.split('\n')[0] and 'RAW' in out.split('\n')[0]


def test_get_devices_json_e_filtro_por_id(capsys):
    cod, out, _ = roda(capsys, 'get', 'devices', 'cpu.0', '-o', 'json')
    assert cod == 0 and [d['id'] for d in json.loads(out)] == ['cpu.0']


def test_describe_device(capsys):
    cod, out, _ = roda(capsys, 'describe', 'device', 'gpu.0')
    assert cod == 0 and 'name: Fake Discrete 8G' in out
    cod, out, _ = roda(capsys, 'describe', 'device', 'gpu.0', '-o', 'json')
    assert json.loads(out)['memory_mb'] == 8192
    cod, _, err = roda(capsys, 'describe', 'device', 'gpu.9')
    assert cod == 2 and 'unknown device: gpu.9' in err and 'get devices' in err
    cod, _, err = roda(capsys, 'describe', 'device')
    assert cod == 2 and 'missing device id' in err


def test_scan_grava_so_onde_mandaram(tmp_path, capsys):
    alvo = tmp_path / 'inv.json'
    cod, out, _ = roda(capsys, 'scan', 'devices', '--file', str(alvo), '-o', 'json')
    assert cod == 0 and json.loads(alvo.read_text(encoding='utf-8')) == json.loads(json.dumps(INV)) and json.loads(out)['device_count'] == 2
    cod, out, _ = roda(capsys, 'scan', 'devices', '-o', 'json')                            # sem --file: só mostra
    assert cod == 0 and json.loads(out)['schema'] == 'hw-ai-probe/inventory/v3' and list(tmp_path.iterdir()) == [alvo]


def test_explain_devices_tem_os_campos(capsys):
    cod, out, _ = roda(capsys, 'explain', 'devices', '-o', 'json')
    campos = json.loads(out)['fields']
    assert cod == 0 and {'id', 'type', 'identified', 'hint', 'vendor', 'name', 'memory_mb', 'backends', 'raw', 'precisions', 'instructions'} <= set(campos)


def test_run_benchmark(tmp_path, capsys):
    cod, out, _ = roda(capsys, 'run', 'benchmark', 'memory', '--size-mb', '2', '-o', 'json')
    assert cod == 0 and json.loads(out)['checked'] is True
    cod, out, _ = roda(capsys, 'run', 'benchmark', 'disk', '--folder', str(tmp_path), '--size-mb', '2', '-o', 'json')
    assert cod == 0 and json.loads(out)['benchmark'] == 'disk'
    cod, _, err = roda(capsys, 'run', 'benchmark', 'disk')
    assert cod == 2 and '--folder' in err
    cod, _, err = roda(capsys, 'run', 'benchmark', 'nada')
    assert cod == 2 and 'unknown benchmark: nada' in err and 'disk' in err and 'memory' in err
    cod, _, err = roda(capsys, 'run', 'benchmark', 'memory', '--size-mb', 'abc')
    assert cod == 2 and '--size-mb' in err


def test_explain_benchmark(capsys):
    cod, out, _ = roda(capsys, 'explain', 'benchmark', '-o', 'json')
    assert cod == 0 and {'benchmark', 'device', 'result', 'elapsed_s', 'checked', 'check'} <= set(json.loads(out)['fields'])


# ---------------- a configuração da lib (os Pythons dos backends), pelo console ----------------
def test_set_backend_python_e_python_search_gravam_a_config_e_get_config_mostra(capsys, tmp_path, monkeypatch):
    arq = tmp_path / 'cfg' / 'config.json'; monkeypatch.setenv('HW_AI_PROBE_CONFIG', str(arq))
    py = tmp_path / 'ov' / 'python.exe'; py.parent.mkdir(); py.write_text('')
    cod, out, _ = roda(capsys, 'set', 'backend-python', 'openvino', str(py), '-o', 'json')
    assert cod == 0 and json.loads(arq.read_text(encoding='utf-8'))['backend_python'] == {'openvino': str(py)}
    cod, out, _ = roda(capsys, 'set', 'python-search', str(tmp_path), '-o', 'json')
    assert cod == 0 and json.loads(arq.read_text(encoding='utf-8'))['python_search'] == [str(tmp_path)]
    cod, out, _ = roda(capsys, 'get', 'config', '-o', 'json')
    d = json.loads(out); from hw_ai_probe.inventario.comum import sanitizar as s      # o console mostra a pasta do usuário como ~
    assert d['file'] == s(str(arq)) and d['backend_python'] == {'openvino': s(str(py))} and d['python_search'] == [s(str(tmp_path))]


def test_set_backend_python_confere_o_que_recebe(capsys, tmp_path, monkeypatch):
    monkeypatch.setenv('HW_AI_PROBE_CONFIG', str(tmp_path / 'config.json'))
    cod, _, err = roda(capsys, 'set', 'backend-python', 'openvino', str(tmp_path / 'nao_existe.exe'))
    assert cod == 2 and 'python not found' in err
    cod, _, err = roda(capsys, 'set', 'backend-python', 'openvino')
    assert cod == 2 and 'usage: hw-ai-probe set backend-python' in err.replace('teste', 'hw-ai-probe') or 'backend-python <backend> <python>' in err
    cod, _, err = roda(capsys, 'set', 'python-search', str(tmp_path / 'nao_existe'))
    assert cod == 2 and 'folder not found' in err


def test_a_config_mostra_a_pasta_do_usuario_como_til(capsys, monkeypatch):
    casa = os.path.expanduser('~'); monkeypatch.setenv('HW_AI_PROBE_CONFIG', os.path.join(casa, '.hw-ai-probe-teste-inexistente', 'config.json'))
    cod, out, _ = roda(capsys, 'get', 'config', '-o', 'json')
    assert cod == 0 and json.loads(out)['file'].startswith('~') and casa not in out


def test_o_inventario_e_coletado_uma_vez_so_por_comando(monkeypatch):
    """get capability e run benchmark ai <id> coletavam o inventário duas vezes (uma para os ids, outra para a conta)"""
    from hw_ai_probe import __main__ as main, ia
    vezes = []
    def levantar(): vezes.append(1); return {'devices': [{'id': 'cpu.0', 'type': 'cpu', 'name': 'x', 'backends': []}], 'memory': {}}
    monkeypatch.setattr(ia, 'declarada', lambda inv, ctx=None: [])
    import io
    assert main.console(levantar).rodar(['get', 'capability', 'cpu.0', '-o', 'json'], saida=io.StringIO()) == 0
    assert len(vezes) == 1
