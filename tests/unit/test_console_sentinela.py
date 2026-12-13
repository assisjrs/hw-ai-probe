"""A saúde pelo console — get runs, get health e logs run, sempre sobre o log que quem chama indicar (--log)."""
import json

import pytest

from hw_ai_probe import sentinela as s
from hw_ai_probe.__main__ import console


def _json(capsys, *argv, codigo=0):
    cod = console(levantar=lambda: {}).rodar(list(argv) + ['-o', 'json']); out = capsys.readouterr().out
    assert cod == codigo, out
    return json.loads(out)


@pytest.fixture
def log(tmp_path):
    arq = str(tmp_path / 'runs.jsonl')
    with s.Execucao(arq, 'ok-1', task='voz', device='gpu.0', expected_s=10): pass
    try:
        with s.Execucao(arq, 'erro-1', task='task-a'): raise MemoryError()
    except MemoryError: pass
    return arq


def test_get_runs_e_health(log, capsys):
    runs = _json(capsys, 'get', 'runs', '--log', log)
    assert [(r['run'], r['status']) for r in runs] == [('ok-1', 'ok'), ('erro-1', 'error')]
    h = _json(capsys, 'get', 'health', '--log', log)
    assert h['run_count'] == 2 and h['ok_count'] == 1 and h['error_count'] == 1 and h['stalled_count'] == 0 and h['healthy'] is False
    assert [p['run'] for p in h['problems']] == ['erro-1'] and h['problems'][0]['error_class'] == 'out_of_memory'


def test_logs_run(log, capsys):
    assert [e['event'] for e in _json(capsys, 'logs', 'run', 'erro-1', '--log', log)] == ['start', 'error']
    assert _json(capsys, 'logs', 'run', 'nada', '--log', log, codigo=2)['hint'].startswith('list the runs')


def test_sem_log_diz_o_que_fazer(capsys):
    assert '--log' in _json(capsys, 'get', 'health', codigo=2)['hint']


def test_a_pasta_do_usuario_sai_como_til(capsys, tmp_path):
    """o log do teste fica dentro da pasta do usuário (o tmp_path do Windows); o nome dele não pode sair na saída"""
    import os
    casa = os.path.expanduser('~'); arq = str(tmp_path / 'runs.jsonl')
    assert arq.lower().startswith(casa.lower())
    with s.Execucao(arq, 'a'): pass
    saida = json.dumps(_json(capsys, 'get', 'health', '--log', arq)) + json.dumps(_json(capsys, 'get', 'runs', '--log', arq))
    assert casa.lower() not in saida.lower() and casa.replace('\\', '\\\\').lower() not in saida.lower()


def test_logs_run_follow_tambem_tira_a_pasta_do_usuario(capsys, tmp_path):
    """o --follow imprimia os eventos crus, com a pasta do usuário"""
    import os
    casa = os.path.expanduser('~'); arq = str(tmp_path / 'runs.jsonl')
    try:
        with s.Execucao(arq, 'b'): raise FileNotFoundError(os.path.join(casa, 'segredo', 'x.bin'))
    except FileNotFoundError: pass
    cod = console(levantar=lambda: {}).rodar(['logs', 'run', 'b', '--log', arq, '--follow']); out = capsys.readouterr().out
    assert cod == 0 and 'segredo' in out and casa.lower() not in out.lower() and casa.replace('\\', '\\\\').lower() not in out.lower()
