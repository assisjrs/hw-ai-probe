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


# ---------------- as saídas falsas e as de verdade, contra o contrato ----------------
def test_inventarios_falsos_do_windows_e_do_linux(tmp_path):
    from test_inv_levantar import ctx_falso
    from test_inv_fontes import _sem_cim
    from test_inv_linux import monta
    for ctx in (ctx_falso(), _sem_cim(), monta(tmp_path)):
        assert contrato.validar(inventario.levantar(ctx), 'inventory') == []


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


def test_todo_campo_das_saidas_tem_explicacao_no_explain():
    """o PowerShell mostrou o explain usage sem o 'name': cada campo do contrato de uma saída tem a linha dele no explain"""
    from hw_ai_probe import __main__ as main
    con = main.console()
    for recurso, saidas in (('devices', ('get devices',)), ('usage', ('get usage',)), ('capability', ('get capability',)),
                            ('runs', ('get runs', 'logs run')), ('health', ('get health',)), ('config', ('get config',)),
                            ('benchmark', ('run benchmark memory', 'run benchmark disk', 'run benchmark ai'))):
        falta = set().union(*(contrato.campos(s) for s in saidas)) - set(con.explicar(recurso)['fields'])
        assert not falta, (recurso, falta)
