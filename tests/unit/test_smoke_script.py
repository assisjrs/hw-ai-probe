"""The parts of the black-smoke smoke test that a run on one machine does not show: what counts as failed, what is hidden from the summary, what
is a difference between two versions (ADR-0032)"""
import importlib.util, os, re

import pytest

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'smoke', 'smoke.py')


@pytest.fixture
def smoke():
    spec = importlib.util.spec_from_file_location('smoke_script', PATH); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def test_a_broken_check_fails_and_a_missing_chip_does_not(smoke):
    """a crash inside a check (a field that is gone) is a failure of the library, not of the script; missing hardware is neither"""
    def broken(lib): smoke.expect(False, 'why')
    def crash(lib): {}['field']
    def no_card(lib): raise smoke.Skip('no card')
    assert smoke.judge(broken, None) == ('FAIL', 'why') and smoke.judge(crash, None)[0] == 'FAIL'
    assert smoke.judge(no_card, None) == ('SKIP', 'no card') and smoke.judge(lambda lib: None, None) == ('PASS', '')


def test_a_release_candidate_owes_what_its_version_promises(smoke):
    """0.5.0rc1 read as something below 0.5.0 would skip the new checks exactly in the rehearsal"""
    assert smoke.number('0.5.0rc1') == smoke.number('0.5.0') > smoke.number('0.4.0') and smoke.number('0.10.0') > smoke.number('0.9.1')


def test_the_summary_hides_who_and_where(smoke, monkeypatch):
    """the summary is made to be pasted in public; the JSON of a failure has the backslashes of Windows doubled"""
    monkeypatch.setattr(smoke.os.path, 'expanduser', lambda p: 'C:\\Users\\maria'); monkeypatch.setattr(smoke.socket, 'gethostname', lambda: 'DESK-9'); monkeypatch.setattr(smoke.getpass, 'getuser', lambda: 'maria')
    clean = smoke.cleaner('C:\\Users\\maria\\Temp\\x')
    text = clean('C:\\Users\\maria\\Temp\\x\\a "C:\\\\Users\\\\maria\\\\b" c:/users/maria/c desk-9 Maria marianne')
    assert 'desk-9' not in text.lower() and text.endswith('<user> marianne') and text.lower().count('maria') == 1, text


def test_differences_name_the_field(smoke):
    """what is gone matters as much as what is new; equal values say nothing"""
    assert smoke.differences({'a': 1, 'b': [1, 2]}, {'b': [1, 3], 'c': 0}, 'x') == ['x.a: gone', 'x.c: new', 'x.b[1]: 2 -> 3']
    assert smoke.differences({'a': 1}, {'a': 1}, 'x') == []


def test_a_chip_without_a_number_must_say_why(smoke):
    """no runtime at all is a machine that cannot show it; a chip that failed in silence is a defect"""
    row = {'device': 'gpu.0', 'checked': False}
    with pytest.raises(AssertionError): smoke.answers_for_every_chip({'devices': [{'device': 'cpu.0', 'checked': True}, row]})
    with pytest.raises(smoke.Skip): smoke.answers_for_every_chip({'devices': [{**row, 'problem': 'no runtime'}]})
    smoke.answers_for_every_chip({'devices': [{'device': 'cpu.0', 'checked': True}, {**row, 'problem': 'no runtime'}]})


def test_the_fingerprint_depends_only_on_the_published_files(smoke):
    """it exists to compare computers: what the installer writes (launchers, RECORD, the .exe of Windows) or the order of the list must not
    change it, and one different file must"""
    linux = [['hw_ai_probe/a.py', 'x'], ['hw_ai_probe/b.json', 'y'], ['../../../bin/hw', 'l1'], ['hw_ai_probe-0.5.0.dist-info/INSTALLER', 'pip']]
    windows = [['../../Scripts/hw.exe', 'w1'], ['hw_ai_probe/b.json', 'y'], ['hw_ai_probe/a.py', 'x'], ['hw_ai_probe-0.5.0.dist-info/INSTALLER', 'uv']]
    assert smoke.fingerprint(linux) == smoke.fingerprint(windows) and re.fullmatch('[0-9a-f]{12}', smoke.fingerprint(linux))
    assert smoke.fingerprint(linux) != smoke.fingerprint([['hw_ai_probe/a.py', 'z'], *linux[1:]]) != smoke.fingerprint([['hw_ai_probe/c.py', 'x'], *linux[1:]])
