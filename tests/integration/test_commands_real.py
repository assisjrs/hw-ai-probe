"""every console command on the real machine: it answers (exit 0) in table, wide and json, each JSON follows contract.json,
and each wrong use exits 2 with {error, hint}. Only the format is checked (the values vary per machine). The configuration goes to
a temporary file (HW_AI_PROBE_CONFIG); 'run benchmark ai' measuring is left out here: it warms every chip (see test_ai.py)."""
import json, os, sys

import pytest

from hw_ai_probe import contract, inventory, sentinel
from hw_ai_probe.__main__ import console


@pytest.fixture(scope='module')
def inv():
    return inventory.collect()                                             # one survey for every command (the slow part)


@pytest.fixture
def place(tmp_path, monkeypatch, inv):
    monkeypatch.setenv('HW_AI_PROBE_CONFIG', str(tmp_path / 'config.json'))
    log = str(tmp_path / 'runs.jsonl')
    sentinel.watch_process(log, 'ok-01', [sys.executable, '-c', 'print(1)'], timeout_s=60)
    sentinel.watch_process(log, 'error-01', [sys.executable, '-c', "raise MemoryError('out of memory')"], timeout_s=60)
    (tmp_path / 'disk').mkdir()
    return {'tmp': str(tmp_path), 'log': log, 'disk': str(tmp_path / 'disk'), 'cpu': next(d['id'] for d in inv['devices'] if d['type'] == 'cpu')}


def _run(inv, capsys, argv):
    code = console(collect=lambda: inv).run(list(argv)); out = capsys.readouterr()
    return code, out.out, out.err


# (arguments, output in contract.json or None); {tmp}, {log}, {disk}, {cpu} come from the fixture
COMMANDS = [
    (['get', 'devices'], 'get devices'), (['describe', 'device', '{cpu}'], None), (['scan', 'devices'], None),
    (['get', 'capability'], 'get capability'), (['get', 'usage'], 'get usage'), (['get', 'config'], 'get config'),
    (['get', 'skill'], 'get skill'),
    (['run', 'benchmark', 'memory', '--size-mb', '16'], 'run benchmark memory'),
    (['run', 'benchmark', 'disk', '--folder', '{disk}', '--size-mb', '16'], 'run benchmark disk'),
    (['get', 'runs', '--log', '{log}'], 'get runs'), (['get', 'health', '--log', '{log}'], 'get health'),
    (['logs', 'run', 'error-01', '--log', '{log}'], 'logs run'),
]
WRONG_USES = [
    ['get', 'nothing'], ['describe', 'device', 'gpu.99'], ['run', 'benchmark'], ['run', 'benchmark', 'xyz'], ['explain', 'nothing'],
    ['run', 'benchmark', 'disk'], ['run', 'benchmark', 'memory', '--size-mb', 'abc'], ['run', 'benchmark', 'memory', '--seconds', '1'],
    ['run', 'benchmark', 'ai', '--seconds', '-1'], ['run', 'benchmark', 'ai', '--folder', '{disk}'], ['get', 'devices', '--bogus'],
    ['scan', 'devices', '--file'], ['get', 'health'], ['get', 'health', '--log', '{tmp}/missing.jsonl'],
    ['get', 'runs', '--log', '{tmp}/missing.jsonl'], ['logs', 'run', 'nobody', '--log', '{log}'], ['set', 'backend-python', 'openvino'],
]


def _fill(argv, place): return [a.format(**place) for a in argv]


@pytest.mark.parametrize('argv,output', COMMANDS, ids=lambda x: ' '.join(x) if isinstance(x, list) else '')
def test_each_command_answers_in_every_format(inv, place, capsys, argv, output):
    argv = _fill(argv, place)
    for fmt in ('table', 'wide'):
        code, out, err = _run(inv, capsys, [*argv, '-o', fmt])
        assert code == 0 and out.strip(), f'{argv} -o {fmt}: exit {code}\n{err}'
    code, out, err = _run(inv, capsys, [*argv, '-o', 'json'])
    assert code == 0, f'{argv} -o json: exit {code}\n{err}'
    data = json.loads(out)
    if output: assert contract.validate(data, output) == [], f'{argv}: outside the contract'


def test_the_files_the_commands_write_follow_the_contract(inv, place, capsys):
    t = place['tmp']
    for argv, file, output in ((['scan', 'devices', '--file', f'{t}/inv.json'], 'inv.json', 'inventory'),
                               (['run', 'benchmark', 'memory', '--size-mb', '16', '--file', f'{t}/mem.json'], 'mem.json', 'run benchmark memory'),
                               (['run', 'benchmark', 'disk', '--folder', place['disk'], '--size-mb', '16', '--file', f'{t}/disk.json'], 'disk.json', 'run benchmark disk')):
        code, _, err = _run(inv, capsys, argv)
        assert code == 0, f'{argv}: exit {code}\n{err}'
        with open(os.path.join(t, file), encoding='utf-8') as f: assert contract.validate(json.load(f), output) == [], file
    code, _, _ = _run(inv, capsys, ['get', 'skill', '--file', f'{t}/skills/SKILL.md'])
    assert code == 0 and os.path.getsize(f'{t}/skills/SKILL.md') > 0


def test_the_builtins_and_explain_of_every_resource(inv, place, capsys):
    for argv in (['version'], ['--version'], ['help'], ['api-resources'], ['completion', 'bash'], ['completion', 'powershell']):
        code, out, err = _run(inv, capsys, argv)
        assert code == 0 and out.strip(), f'{argv}: exit {code}\n{err}'
    code, out, _ = _run(inv, capsys, ['api-resources', '-o', 'json'])
    for resource in sorted({r['resource'] for r in json.loads(out)}):
        code, out, err = _run(inv, capsys, ['explain', resource, '-o', 'json'])
        assert code == 0 and json.loads(out)['fields'], f'explain {resource}: exit {code}\n{err}'


def test_the_settings_are_written_where_the_configuration_points(inv, place, capsys, monkeypatch):
    from hw_ai_probe.inventory import common          # where it writes, not whether this Python has openvino (a unit test covers that)
    monkeypatch.setattr(common, 'python_has_module', lambda python, module: True)
    for argv in (['set', 'python-search', place['tmp']], ['set', 'python-search', place['disk'], '--add'],
                 ['set', 'backend-python', 'openvino', sys.executable]):
        code, _, err = _run(inv, capsys, argv)
        assert code == 0, f'{argv}: exit {code}\n{err}'
    code, out, _ = _run(inv, capsys, ['get', 'config', '-o', 'json'])
    c = json.loads(out)
    assert code == 0 and len(c['python_search']) == 2 and c['backend_python'].get('openvino') and os.path.isfile(os.path.join(place['tmp'], 'config.json'))


def test_logs_run_follow_ends_with_the_run(inv, place, capsys):
    code, out, _ = _run(inv, capsys, ['logs', 'run', 'error-01', '--log', place['log'], '--follow'])
    assert code == 0 and json.loads(out.splitlines()[-1])['event'] == 'error'


@pytest.mark.parametrize('argv', WRONG_USES, ids=lambda x: ' '.join(x))
def test_each_wrong_use_exits_2_with_error_and_hint(inv, place, capsys, argv):
    code, out, _ = _run(inv, capsys, [*_fill(argv, place), '-o', 'json'])
    assert code == 2 and set(json.loads(out)) == {'error', 'hint'}, out
