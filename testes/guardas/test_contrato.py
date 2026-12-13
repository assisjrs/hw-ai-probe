"""O contrato das saídas (hw_ai_probe/contrato.json)
diz cada campo, o tipo e se pode ser null ou faltar; os nomes seguem a regra (inglês snake_case, a medida termina na unidade). Trocar
max_clock_mhz por base_clock_mhz sem este teste passaria despercebido: aqui a troca quebra a impressão digital do contrato."""
import hashlib, json, os

import pytest

from hw_ai_probe import benchmarks, contrato, inventario, sentinela, uso

# a impressão digital de cada versão do contrato: mudou um campo sem subir a versão (e migrar os arquivos guardados)? quebra aqui
IMPRESSOES = {1: '8d2ab1a7b64d8be4'}


def _digital():
    c = contrato.carregar()
    corpo = json.dumps({k: c[k] for k in ('inventory_schema', 'measurements_schema', 'units', 'types', 'outputs')}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(corpo.encode('utf-8')).hexdigest()[:16]


def test_a_impressao_digital_da_versao_esta_pinada():
    c = contrato.carregar()
    assert IMPRESSOES.get(c['version']) == _digital(), (
        f"o contrato mudou: suba 'version' (e o inventory_schema se o inventário mudou), migre os arquivos guardados e pine {_digital()}")


def test_os_nomes_do_contrato_seguem_a_regra():
    assert contrato.erros_de_nome() == []


def test_o_esquema_do_inventario_vem_do_contrato():
    assert inventario.SCHEMA == contrato.carregar()['inventory_schema']


# ---------------- o validador pega o que deve pegar (um teste que não falha é defeito) ----------------
@pytest.mark.parametrize('estraga, acha', [
    (lambda d: d.update(extra=1), 'unknown field'),
    (lambda d: d.pop('name'), 'missing field'),
    (lambda d: d.update(memory_mb='8'), 'expected int'),
    (lambda d: d.update(identified=None), 'null'),
    (lambda d: d['raw'].update(PNPDeviceID='x'), 'naming rule'),
    (lambda d: d['backends'].append({'name': 'x', 'indice': 0}), 'unknown field'),
])
def test_o_validador_pega_o_defeito(estraga, acha):
    from hw_ai_probe.inventario import comum
    d = comum.dispositivo('gpu', id='gpu.0', name='Fake'); d['backends'] = [{'name': 'cuda', 'index': 0}]
    assert contrato.validar(d, 'device') == []
    estraga(d)
    assert any(acha in e for e in contrato.validar(d, 'device'))


def test_o_tipo_de_medida_sem_unidade_quebra_a_regra():
    assert any('unit' in e for e in contrato.erros_de_nome({'outputs': {'x': {'speed': 'num'}}, 'types': {}, 'units': ['_mb']}))


def test_a_hora_termina_em_at_e_e_iso_utc():
    assert any('_at' in e for e in contrato.erros_de_nome({'outputs': {'x': {'ts': 'time'}}, 'types': {}, 'units': []}))
    assert contrato._erros('2026-12-12 10:00', 'time', 'x', contrato.carregar()) and not contrato._erros('2026-12-12T10:00:00Z', 'time', 'x', contrato.carregar())


# ---------------- as saídas falsas e as de verdade, contra o contrato ----------------
def test_inventarios_falsos_do_windows_e_do_linux(tmp_path):
    from test_inv_levantar import ctx_falso
    from test_inv_fontes import _sem_cim
    from test_inv_linux import monta
    for ctx in (ctx_falso(), _sem_cim(), monta(tmp_path)):
        assert contrato.validar(inventario.levantar(ctx), 'inventory') == []


def test_a_npu_do_cim_tem_o_raw_no_padrao():
    from test_inv_levantar import ctx_falso
    npu = next(d for d in inventario.levantar(ctx_falso())['devices'] if d['type'] == 'npu')
    assert set(npu['raw']) == {'name', 'manufacturer', 'pnp_class', 'pnp_device_id'}


def test_execucoes_saude_e_eventos(tmp_path):
    log = str(tmp_path / 'runs.jsonl')
    with sentinela.Execucao(log, 'a', task='t', device='cpu.0', expected_s=5) as e: e.batimento('ok')
    try:
        with sentinela.Execucao(log, 'b') as e: raise RuntimeError('CUDA out of memory')
    except RuntimeError: pass
    from hw_ai_probe import __main__ as main
    for args, nome in ((['get', 'runs'], 'get runs'), (['get', 'health'], 'get health'), (['logs', 'run', 'a'], 'logs run'),
                       (['logs', 'run', 'b'], 'logs run')):                  # a terminou bem (evento end), b com erro
        import io
        buf = io.StringIO(); assert main.console().rodar(args + ['--log', log, '-o', 'json'], saida=buf) == 0
        saida = json.loads(buf.getvalue())
        assert contrato.validar(saida, nome) == [], nome


def test_o_arquivo_de_medidas_e_cada_medida(tmp_path):
    from hw_ai_probe import medidas
    arq = str(tmp_path / 'measurements.json')
    medidas.gravar(arq, {'tasks': {'whisper': {'gpu.0': {'value': 47.4, 'unit': 'x realtime', 'quality': 'ok', 'checked': True,
                                                          'measured_at': medidas.agora(), 'source': 'bench'}}}})
    d = medidas.carregar(arq)
    assert d['schema'] == contrato.carregar()['measurements_schema'] and contrato.validar(d, 'measurements file') == []
    assert all(contrato.validar(m, 'measure') == [] for t in d['tasks'].values() for m in t.values())


def test_a_api_python_do_uso_das_placas(monkeypatch):
    from hw_ai_probe import uso_gpu
    from hw_ai_probe.inventario.backends import cuda
    import types
    monkeypatch.setattr('subprocess.run', lambda cmd, **kw: types.SimpleNamespace(
        stdout='123, 512, python.exe\n' if 'compute-apps' in cmd[1] else ('0, Fake A, 35, 2048, 8188, 53, 2010\n' if 'index' in cmd[1] else '2048, 8188, 35\n'),
        returncode=0))
    assert contrato.validar(cuda.uso_dispositivos(), 'python: uso_gpu.ler_dispositivos()') == []
    assert contrato.validar(cuda.uso(), 'python: uso_gpu.ler_agora()') == []
    assert contrato.validar(uso_gpu.VAZIA, 'python: uso_gpu.ler_agora()') == []


def test_os_campos_do_explain_existem_no_contrato():
    from hw_ai_probe import __main__ as main
    con = main.console()
    for recurso, saida in (('devices', 'get devices'), ('usage', 'get usage'), ('benchmark', 'run benchmark memory'), ('runs', 'get runs'),
                           ('health', 'get health'), ('config', 'get config')):
        junto = {'benchmark': ('run benchmark disk', 'run benchmark ai'), 'runs': ('logs run',)}.get(recurso, ())   # o explain junta os comandos do recurso
        campos = contrato.campos(saida).union(*(contrato.campos(j) for j in junto))
        sobra = set(con.explicar(recurso)['fields']) - campos - {'warnings'}       # warnings: do inventário (scan devices)
        assert not sobra, (recurso, sobra)


@pytest.mark.parametrize('valor, spec', [(float('nan'), 'num'), (-1, 'count'), ('9999-99-99T99:99Z', 'time'), (float('inf'), 'num?')])
def test_o_validador_recusa_numero_invalido_e_hora_impossivel(valor, spec):
    assert contrato._erros(valor, spec, 'x', contrato.carregar())


def test_tipo_nomeado_com_interrogacao_aceita_null():
    assert contrato._erros(None, 'warning?', 'x', contrato.carregar()) == []


def test_todo_campo_das_saidas_tem_explicacao_no_explain():
    """o PowerShell mostrou o explain usage sem o 'name': cada campo do contrato de uma saída tem a linha dele no explain"""
    from hw_ai_probe import __main__ as main
    con = main.console()
    for recurso, saida in (('devices', 'get devices'), ('usage', 'get usage'), ('capability', 'get capability'), ('runs', 'get runs')):
        falta = contrato.campos(saida) - set(con.explicar(recurso)['fields'])
        assert not falta, (recurso, falta)
