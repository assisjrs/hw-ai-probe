"""Inventory and benchmark console (FAKE inventory injected)."""
import json, os

import pytest

from hw_ai_probe import __main__ as main
from hw_ai_probe.inventory.common import new_device

INV = {'schema': 'hw-ai-probe/inventory/v3', 'os': {'system': 'Windows', 'release': '11', 'machine': 'AMD64'},
       'devices': [new_device('gpu', id='gpu.0', name='Fake Discrete 8G', vendor='V', memory_mb=8192, backends=[{'name': 'cuda', 'index': 0}, {'name': 'openvino', 'device': 'GPU.1'}]),
                   new_device('cpu', id='cpu.0', name='Fake CPU')],
       'memory': {'memory_mb': 1, 'modules': []}, 'disks': [], 'audio': []}


def run_cmd(capsys, *argv):
    exit_code = main.console(collect=lambda: INV).run(list(argv)); o = capsys.readouterr(); return exit_code, o.out, o.err


def test_get_devices_default_table_and_wide(capsys):
    exit_code, out, _ = run_cmd(capsys, 'get', 'devices')
    assert exit_code == 0 and out.split('\n')[0].split() == ['ID', 'TYPE', 'NAME', 'MEMORY_MB', 'BACKENDS']
    assert 'cuda:0, openvino:GPU.1' in out
    exit_code, out, _ = run_cmd(capsys, 'get', 'devices', '-o', 'wide')
    assert 'DRIVER_VERSION' in out.split('\n')[0] and 'RAW' in out.split('\n')[0]


def test_get_devices_json_and_filter_by_id(capsys):
    exit_code, out, _ = run_cmd(capsys, 'get', 'devices', 'cpu.0', '-o', 'json')
    assert exit_code == 0 and [d['id'] for d in json.loads(out)] == ['cpu.0']


def test_describe_device(capsys):
    exit_code, out, _ = run_cmd(capsys, 'describe', 'device', 'gpu.0')
    assert exit_code == 0 and 'name: Fake Discrete 8G' in out
    exit_code, out, _ = run_cmd(capsys, 'describe', 'device', 'gpu.0', '-o', 'json')
    assert json.loads(out)['memory_mb'] == 8192
    exit_code, _, err = run_cmd(capsys, 'describe', 'device', 'gpu.9')
    assert exit_code == 2 and 'unknown device: gpu.9' in err and 'get devices' in err
    exit_code, _, err = run_cmd(capsys, 'describe', 'device')
    assert exit_code == 2 and 'missing device id' in err


def test_describe_device_takes_one_id_and_refuses_more():
    """describe device gpu.0 gpu.1 showed gpu.0 only and dropped gpu.1 without a word (exit 0); describe device gpu.0 gpu.9
    showed gpu.0 and did not say gpu.9 does not exist. Now a second id is an error that says how to see several devices"""
    import io
    out, err = io.StringIO(), io.StringIO()
    exit_code = main.console(collect=lambda: INV).run(['describe', 'device', 'gpu.0', 'cpu.0'], output=out, errors=err)
    assert exit_code == 2 and out.getvalue() == ''
    assert 'describe device takes one id' in err.getvalue() and 'get devices gpu.0 cpu.0 -o wide' in err.getvalue()


def test_scan_writes_only_where_told(tmp_path, capsys):
    target = tmp_path / 'inv.json'
    exit_code, out, _ = run_cmd(capsys, 'scan', 'devices', '--file', str(target), '-o', 'json')
    assert exit_code == 0 and json.loads(target.read_text(encoding='utf-8')) == json.loads(json.dumps(INV)) and json.loads(out)['device_count'] == 2
    exit_code, out, _ = run_cmd(capsys, 'scan', 'devices', '-o', 'json')                            # without --file: only shows
    assert exit_code == 0 and json.loads(out)['schema'] == 'hw-ai-probe/inventory/v3' and list(tmp_path.iterdir()) == [target]


def test_explain_devices_has_the_fields(capsys):
    exit_code, out, _ = run_cmd(capsys, 'explain', 'devices', '-o', 'json')
    fields = json.loads(out)['fields']
    assert exit_code == 0 and {'id', 'type', 'identified', 'hint', 'vendor', 'name', 'memory_mb', 'backends', 'raw', 'precisions', 'instructions'} <= set(fields)


def test_run_benchmark(tmp_path, capsys):
    exit_code, out, _ = run_cmd(capsys, 'run', 'benchmark', 'memory', '--size-mb', '2', '-o', 'json')
    assert exit_code == 0 and json.loads(out)['checked'] is True
    exit_code, out, _ = run_cmd(capsys, 'run', 'benchmark', 'disk', '--folder', str(tmp_path), '--size-mb', '2', '-o', 'json')
    assert exit_code == 0 and json.loads(out)['benchmark'] == 'disk'
    exit_code, _, err = run_cmd(capsys, 'run', 'benchmark', 'disk')
    assert exit_code == 2 and '--folder' in err
    exit_code, _, err = run_cmd(capsys, 'run', 'benchmark', 'nothing')
    assert exit_code == 2 and 'unknown benchmark: nothing' in err and 'disk' in err and 'memory' in err
    exit_code, _, err = run_cmd(capsys, 'run', 'benchmark', 'memory', '--size-mb', 'abc')
    assert exit_code == 2 and '--size-mb' in err


def test_explain_benchmark(capsys):
    exit_code, out, _ = run_cmd(capsys, 'explain', 'benchmark', '-o', 'json')
    assert exit_code == 0 and {'benchmark', 'device', 'result', 'elapsed_s', 'checked', 'check'} <= set(json.loads(out)['fields'])


# ---------------- the library configuration (the backends' Pythons), through the console ----------------
def test_set_backend_python_and_python_search_write_the_config_and_get_config_shows_it(capsys, tmp_path, monkeypatch):
    path = tmp_path / 'cfg' / 'config.json'; monkeypatch.setenv('HW_AI_PROBE_CONFIG', str(path))
    from hw_ai_probe.inventory import common; monkeypatch.setattr(common, 'python_has_module', lambda python, module: True)
    py = tmp_path / 'ov' / 'python.exe'; py.parent.mkdir(); py.write_text('')
    exit_code, out, _ = run_cmd(capsys, 'set', 'backend-python', 'openvino', str(py), '-o', 'json')
    assert exit_code == 0 and json.loads(path.read_text(encoding='utf-8'))['backend_python'] == {'openvino': str(py)}
    exit_code, out, _ = run_cmd(capsys, 'set', 'python-search', str(tmp_path), '-o', 'json')
    assert exit_code == 0 and json.loads(path.read_text(encoding='utf-8'))['python_search'] == [str(tmp_path)]
    exit_code, out, _ = run_cmd(capsys, 'get', 'config', '-o', 'json')
    d = json.loads(out); from hw_ai_probe.inventory.common import sanitize as s      # the console shows the user folder as ~
    assert d['file'] == s(str(path)) and d['backend_python'] == {'openvino': s(str(py))} and d['python_search'] == [s(str(tmp_path))]


def test_set_backend_python_validates_what_it_receives(capsys, tmp_path, monkeypatch):
    monkeypatch.setenv('HW_AI_PROBE_CONFIG', str(tmp_path / 'config.json'))
    exit_code, _, err = run_cmd(capsys, 'set', 'backend-python', 'openvino', str(tmp_path / 'does_not_exist.exe'))
    assert exit_code == 2 and 'python not found' in err
    exit_code, _, err = run_cmd(capsys, 'set', 'backend-python', 'openvino')
    assert exit_code == 2 and 'usage: hw-ai-probe set backend-python' in err.replace('test', 'hw-ai-probe') or 'backend-python <backend> <python>' in err
    exit_code, _, err = run_cmd(capsys, 'set', 'python-search', str(tmp_path / 'does_not_exist'))
    assert exit_code == 2 and 'folder not found' in err


def test_set_backend_python_with_too_many_words_says_so_and_asks_for_quotes(capsys, tmp_path, monkeypatch):
    """a python path with a space and no quotes (C:\\Program Files\\...) reaches the command as two words: it answered 'missing
    backend or python', though both were there. Too many words is its own error, and the hint asks to quote the path"""
    monkeypatch.setenv('HW_AI_PROBE_CONFIG', str(tmp_path / 'config.json'))
    exit_code, _, err = run_cmd(capsys, 'set', 'backend-python', 'openvino', 'C:\\Program', 'Files\\env\\python.exe')
    assert exit_code == 2 and 'missing' not in err
    assert 'set backend-python takes a backend and a python, got 3 words' in err and 'quotes' in err


def test_the_config_shows_the_user_folder_as_a_tilde(capsys, monkeypatch):
    home_dir = os.path.expanduser('~'); monkeypatch.setenv('HW_AI_PROBE_CONFIG', os.path.join(home_dir, '.hw-ai-probe-test-nonexistent', 'config.json'))
    exit_code, out, _ = run_cmd(capsys, 'get', 'config', '-o', 'json')
    assert exit_code == 0 and json.loads(out)['file'].startswith('~') and home_dir not in out


def test_the_inventory_is_collected_once_per_command(monkeypatch):
    """get capability and run benchmark ai <id> used to collect the inventory twice (once for the ids, once for the computation)"""
    from hw_ai_probe import __main__ as main, ai
    collect_calls = []
    def collect(): collect_calls.append(1); return {'devices': [{'id': 'cpu.0', 'type': 'cpu', 'name': 'x', 'backends': []}], 'memory': {}}
    monkeypatch.setattr(ai, 'declared', lambda inv, ctx=None: [])
    import io
    assert main.console(collect).run(['get', 'capability', 'cpu.0', '-o', 'json'], output=io.StringIO()) == 0
    assert len(collect_calls) == 1


def test_set_backend_python_refuses_a_backend_that_does_not_exist(capsys, tmp_path, monkeypatch):
    """a typo in the backend name must not be saved in silence (it would never be used): the error lists the valid backends"""
    monkeypatch.setenv('HW_AI_PROBE_CONFIG', str(tmp_path / 'config.json'))
    py = tmp_path / 'python.exe'; py.write_text('')
    exit_code, _, err = run_cmd(capsys, 'set', 'backend-python', 'xyz', str(py))
    assert exit_code == 2 and 'unknown backend: xyz' in err and 'cuda' in err and 'openvino' in err
    assert not (tmp_path / 'config.json').exists()


def test_set_backend_python_refuses_a_python_without_the_backend_module(capsys, tmp_path, monkeypatch):
    """a Python that does not have the backend module (openvino) must not be saved: the measurement would never run there"""
    from hw_ai_probe.inventory import common
    monkeypatch.setenv('HW_AI_PROBE_CONFIG', str(tmp_path / 'config.json'))
    monkeypatch.setattr(common, 'python_has_module', lambda python, module: False)
    py = tmp_path / 'python.exe'; py.write_text('')
    exit_code, _, err = run_cmd(capsys, 'set', 'backend-python', 'openvino', str(py))
    assert exit_code == 2 and 'openvino' in err and 'not installed' in err and 'pip install' in err
    assert not (tmp_path / 'config.json').exists()
    monkeypatch.setattr(common, 'python_has_module', lambda python, module: module == 'torch')
    exit_code, out, _ = run_cmd(capsys, 'set', 'backend-python', 'cuda', str(py), '-o', 'json')
    assert exit_code == 0 and json.loads(out)['backend_python'] == {'cuda': common.sanitize(str(py))}


def test_run_benchmark_ai_backend_must_be_a_runtime_that_measures(capsys, monkeypatch):
    """--backend takes the name of a runtime that measures (cuda, openvino…); a typo or an empty value is an error that lists them"""
    from hw_ai_probe import ai
    monkeypatch.setattr(ai, 'measure', lambda *a, **k: pytest.fail('the AI benchmark must not start'))
    exit_code, _, err = run_cmd(capsys, 'run', 'benchmark', 'ai', '--backend=')
    assert exit_code == 2 and 'missing value for --backend' in err
    exit_code, _, err = run_cmd(capsys, 'run', 'benchmark', 'ai', '--backend', 'cudda')
    assert exit_code == 2 and 'unknown backend: cudda' in err and 'cuda' in err and 'openvino' in err


def test_memory_and_disk_write_their_result_with_file(tmp_path, capsys):
    """'run benchmark memory --file f.json' answered 0 and wrote nothing (only ai used --file); now every benchmark writes what it shows"""
    for name, extra in (('memory', []), ('disk', ['--folder', str(tmp_path)])):
        target = tmp_path / 'out' / f'{name}.json'
        exit_code, out, _ = run_cmd(capsys, 'run', 'benchmark', name, *extra, '--size-mb', '2', '--file', str(target), '-o', 'json')
        assert exit_code == 0 and target.exists()
        assert json.loads(target.read_text(encoding='utf-8'))['benchmark'] == name == json.loads(out)['benchmark']


def test_an_option_of_another_benchmark_is_an_error(tmp_path, capsys):
    """--seconds on memory, --folder on ai, --size-mb on ai were accepted and ignored in silence: the reader thought they counted"""
    for argv in (('memory', '--seconds', '9'), ('memory', '--folder', str(tmp_path)), ('ai', '--size-mb', '64'), ('ai', '--folder', str(tmp_path)),
                 ('disk', '--folder', str(tmp_path), '--seconds', '1')):
        exit_code, out, _ = run_cmd(capsys, 'run', 'benchmark', *argv, '-o', 'json')
        e = json.loads(out)
        assert exit_code == 2 and 'does not apply' in e['error'] and 'accepts' in e['hint'], argv


def test_explain_of_the_set_commands_describes_what_they_return(capsys):
    """set backend-python and set python-search return the configuration (file, backend_python, python_search), but their explain
    came out with no field at all"""
    for resource in ('backend-python', 'python-search'):
        exit_code, out, _ = run_cmd(capsys, 'explain', resource, '-o', 'json')
        assert exit_code == 0 and set(json.loads(out)['fields']) == {'file', 'backend_python', 'python_search'}, resource


def test_a_file_that_cannot_be_written_names_the_path(capsys, tmp_path):
    """'could not write the file: Not a directory' did not say which file: the error names it"""
    blocker = tmp_path / 'plain.txt'; blocker.write_text('')
    for argv in (('scan', 'devices'), ('get', 'skill')):
        target = blocker / 'out.json'
        exit_code, out, _ = run_cmd(capsys, *argv, '--file', str(target), '-o', 'json')
        e = json.loads(out)
        assert exit_code == 2 and e['error'].startswith('could not write ') and 'out.json' in e['error'] and '--file' in e['hint'], argv


def test_a_bad_size_says_what_was_given(capsys):
    """--size-mb -5 answered 'invalid --size-mb: True' (the -5 was read as another option and dropped) and --size-mb with no value
    said the same 'True': the error shows what was typed, or that the value is missing"""
    for argv, error in ((['--size-mb', '-5'], 'invalid --size-mb: -5'), (['--size-mb'], 'missing value for --size-mb'),
                        (['--size-mb='], 'missing value for --size-mb'), (['--size-mb', '1.5'], 'invalid --size-mb: 1.5')):
        exit_code, out, _ = run_cmd(capsys, 'run', 'benchmark', 'memory', *argv, '-o', 'json')
        e = json.loads(out)
        assert exit_code == 2 and e['error'] == error and '--size-mb 128' in e['hint'], argv


def test_a_bad_seconds_says_what_was_given():
    """the same 'True' came out of --seconds with no value; checked on the parsing function, without starting the AI benchmark"""
    from hw_ai_probe import commands
    from hw_ai_probe.console import Error
    for value, error in ((True, 'missing value for --seconds'), ('', 'missing value for --seconds'), ('-1', 'invalid --seconds: -1')):
        with pytest.raises(Error) as e: commands._seconds({'seconds': value}, 1)
        assert e.value.message == error and '--seconds 2' in e.value.hint


def test_memory_and_disk_refuse_a_device_name(capsys, monkeypatch, tmp_path):
    """run benchmark memory gpu.0 measured the RAM and dropped gpu.0 in silence (the reader thought it measured the GPU): only the AI
    benchmark takes devices"""
    from hw_ai_probe import benchmarks
    monkeypatch.setattr(benchmarks, 'memory', lambda **k: pytest.fail('the memory benchmark must not start'))
    monkeypatch.setattr(benchmarks, 'disk', lambda *a, **k: pytest.fail('the disk benchmark must not start'))
    for argv in (('memory', 'gpu.0'), ('disk', 'sda', '--folder', str(tmp_path))):
        exit_code, out, _ = run_cmd(capsys, 'run', 'benchmark', *argv, '-o', 'json')
        e = json.loads(out)
        assert exit_code == 2 and e['error'] == f'run benchmark {argv[0]} takes no device: {argv[1]}' and 'run benchmark ai' in e['hint']


def test_explain_benchmark_describes_the_shared_fields_for_every_benchmark(capsys):
    """device, checked and check came out with the AI text ('the generic id (cpu.0, gpu.0, npu.0)'), wrong for memory and disk,
    whose device is 'memory' or 'disk': the shared fields describe every benchmark; the notes say what they warn about"""
    exit_code, out, _ = run_cmd(capsys, 'explain', 'benchmark', '-o', 'json')
    f = json.loads(out)['fields']
    assert exit_code == 0 and all(w in f['device'] for w in ('memory', 'disk', 'cpu.0'))
    assert 'ai' in f['checked'] and 'automatic check' in f['checked'] and 'errors' in f['check']
    assert all(w in f['note'] for w in ('cache', 'held in memory'))


def test_paths_take_the_home_tilde_and_are_kept_absolute(capsys, monkeypatch, tmp_path):
    """the tool shows paths with ~, but --folder '~/x' answered 'folder not found' (only the shell expands ~, and not inside quotes);
    a relative folder came out as '.', and set backend-python saved a relative python that only worked from that folder. Every path
    option takes ~ and is used and saved as an absolute path"""
    from hw_ai_probe import benchmarks
    from hw_ai_probe.inventory import common
    monkeypatch.setenv('HOME', str(tmp_path)); monkeypatch.setenv('USERPROFILE', str(tmp_path))
    monkeypatch.setenv('HW_AI_PROBE_CONFIG', str(tmp_path / 'config.json')); monkeypatch.chdir(tmp_path)
    (tmp_path / 'd').mkdir(); (tmp_path / 'envs').mkdir(); (tmp_path / 'py').write_text('')
    exit_code, out, _ = run_cmd(capsys, 'run', 'benchmark', 'disk', '--folder', '~/d', '--size-mb', '1', '-o', 'json')
    assert exit_code == 0 and json.loads(out)['folder'] == os.path.join('~', 'd')
    exit_code, out, _ = run_cmd(capsys, 'run', 'benchmark', 'disk', '--folder', 'd', '--size-mb', '1', '-o', 'json')
    assert exit_code == 0 and json.loads(out)['folder'] == os.path.join('~', 'd')
    monkeypatch.setattr(benchmarks, 'memory', lambda **k: {'benchmark': 'memory'})
    assert run_cmd(capsys, 'run', 'benchmark', 'memory', '--file', '~/out/m.json')[0] == 0 and (tmp_path / 'out' / 'm.json').exists()
    monkeypatch.setattr(common, 'python_has_module', lambda python, module: True)
    assert run_cmd(capsys, 'set', 'backend-python', 'openvino', 'py')[0] == 0
    assert run_cmd(capsys, 'set', 'python-search', '~/envs')[0] == 0
    saved = json.loads((tmp_path / 'config.json').read_text(encoding='utf-8'))
    assert saved['backend_python']['openvino'] == str(tmp_path / 'py') and saved['python_search'] == [str(tmp_path / 'envs')]
    (tmp_path / 'runs.jsonl').write_text('')
    assert run_cmd(capsys, 'get', 'runs', '--log', '~/runs.jsonl')[0] == 0


def test_the_benchmark_help_names_the_options_of_each_benchmark(capsys):
    """the help gave --size-mb only to disk, though memory takes it too: each benchmark's part of the help names every option it
    accepts (BENCHMARK_OPTIONS), so the two cannot drift apart"""
    from hw_ai_probe import commands
    exit_code, out, _ = run_cmd(capsys, 'api-resources', '-o', 'json')
    text = next(r['help'] for r in json.loads(out) if r['resource'] == 'benchmark')
    parts = {p.strip().partition(' ')[0]: p.strip().partition(' ')[2] for p in text.split(':', 1)[1].split(';')[0].split(' | ')}
    for name, options in commands.BENCHMARK_OPTIONS.items():
        for o in options:
            assert f'--{o.replace("_", "-")}' in (parts[name] if o != 'file' else text), (name, o)


def test_file_with_an_empty_path_is_an_error(capsys, monkeypatch):
    """--file= (an empty path) was ignored in silence: the result was not written and nothing said so"""
    from hw_ai_probe import benchmarks
    monkeypatch.setattr(benchmarks, 'memory', lambda **k: {'benchmark': 'memory'})
    exit_code, out, _ = run_cmd(capsys, 'run', 'benchmark', 'memory', '--file=', '-o', 'json')
    assert exit_code == 2 and json.loads(out)['error'] == 'missing file after --file'
