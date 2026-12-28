"""hw-ai-probe run smoke-test: whoever installed the library checks it on their machine, without the source code (ADR-0045)"""
import json

import pytest

from hw_ai_probe import __main__, contract, smoke

RESULT = {'version': '9.9.9', 'fingerprint': None, 'file_count': 1, 'intact_file_count': 1, 'system': 'X', 'python_version': '3.10', 'devices': [], 'heavy': False, 'passed_count': 1,
          'failed_count': 0, 'skipped_count': 0, 'elapsed_s': 1, 'hint': None, 'checks': [{'since': '0.1.0', 'check': 'it works', 'status': 'PASS', 'detail': None}]}


@pytest.fixture
def ran(monkeypatch):
    """the options each run got; ran.result is what it answers"""
    class Ran(list): result = RESULT
    calls = Ran()
    def run(**options): calls.append(options); options.pop('show')(RESULT['checks'][0], 1, 1); return calls.result
    monkeypatch.setattr(smoke, 'run', run); return calls


def call(capsys, *argv):
    code = __main__.main(['run', 'smoke-test', *argv]); out = capsys.readouterr(); return code, out.out, out.err


def test_it_shows_each_check_and_its_json_is_the_contract(ran, capsys):
    code, out, err = call(capsys); assert code == 0 and 'it works' in out and '1/1' in err and 'it works' in err
    code, out, _ = call(capsys, '-o', 'json'); assert code == 0 and contract.validate(json.loads(out), 'run smoke-test') == []


def test_a_check_that_failed_is_the_exit_code(ran, capsys, tmp_path):
    """a script that updates a machine reads only the exit code; the result is shown and written all the same"""
    ran.result = {**RESULT, 'failed_count': 1}; code, out, _ = call(capsys, '-o', 'json', '--file', str(tmp_path / 'r.json'))
    assert code == 1 and json.loads(out) == ran.result == json.loads((tmp_path / 'r.json').read_text(encoding='utf-8'))


def test_heavy_uses_the_runtimes_the_person_configured(ran, capsys, tmp_path, monkeypatch):
    """without them, every chip whose runtime lives in another environment would be skipped; a configuration that does not exist is no error"""
    file = tmp_path / 'mine.json'; monkeypatch.setenv('HW_AI_PROBE_CONFIG', str(file))
    call(capsys, '--heavy'); assert ran[-1] == {'heavy': True, 'config': None}
    file.write_text('{}'); call(capsys, '--heavy'); assert ran[-1] == {'heavy': True, 'config': str(file)}
    call(capsys); assert ran[-1] == {'heavy': False, 'config': None}


def test_nothing_to_test_and_a_wrong_option_are_errors_with_a_hint(ran, capsys, monkeypatch):
    assert call(capsys, '--heavy', 'yes')[0] == 2 and call(capsys, 'gpu.0')[0] == 2 and not ran
    def absent(**options): raise smoke.NotInstalled('No module named hw_ai_probe')
    monkeypatch.setattr(smoke, 'run', absent); code, out, _ = call(capsys, '-o', 'json')
    assert code == 2 and 'pip install' in json.loads(out)['hint']
