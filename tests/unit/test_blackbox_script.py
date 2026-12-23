"""The parts of the black-box smoke test that a run on one machine does not show: what counts as failed, what is hidden from the summary, what
is a difference between two versions (ADR-0032)"""
import importlib.util, os

import pytest

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'blackbox', 'blackbox.py')


@pytest.fixture
def box():
    spec = importlib.util.spec_from_file_location('blackbox_script', PATH); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def test_a_broken_check_fails_and_a_missing_chip_does_not(box):
    """a crash inside a check (a field that is gone) is a failure of the library, not of the script; missing hardware is neither"""
    def broken(lib): box.expect(False, 'why')
    def crash(lib): {}['field']
    def no_card(lib): raise box.Skip('no card')
    assert box.judge(broken, None) == ('FAIL', 'why') and box.judge(crash, None)[0] == 'FAIL'
    assert box.judge(no_card, None) == ('SKIP', 'no card') and box.judge(lambda lib: None, None) == ('PASS', '')


def test_a_release_candidate_owes_what_its_version_promises(box):
    """0.5.0rc1 read as something below 0.5.0 would skip the new checks exactly in the rehearsal"""
    assert box.number('0.5.0rc1') == box.number('0.5.0') > box.number('0.4.0') and box.number('0.10.0') > box.number('0.9.1')


def test_the_summary_hides_who_and_where(box, monkeypatch):
    """the summary is made to be pasted in public; the JSON of a failure has the backslashes of Windows doubled"""
    monkeypatch.setattr(box.os.path, 'expanduser', lambda p: 'C:\\Users\\maria'); monkeypatch.setattr(box.socket, 'gethostname', lambda: 'DESK-9'); monkeypatch.setattr(box.getpass, 'getuser', lambda: 'maria')
    clean = box.cleaner('C:\\Users\\maria\\Temp\\x')
    text = clean('C:\\Users\\maria\\Temp\\x\\a "C:\\\\Users\\\\maria\\\\b" c:/users/maria/c desk-9 Maria marianne')
    assert 'desk-9' not in text.lower() and text.endswith('<user> marianne') and text.lower().count('maria') == 1, text


def test_differences_name_the_field(box):
    """what is gone matters as much as what is new; equal values say nothing"""
    assert box.differences({'a': 1, 'b': [1, 2]}, {'b': [1, 3], 'c': 0}, 'x') == ['x.a: gone', 'x.c: new', 'x.b[1]: 2 -> 3']
    assert box.differences({'a': 1}, {'a': 1}, 'x') == []


def test_a_chip_without_a_number_must_say_why(box):
    """no runtime at all is a machine that cannot show it; a chip that failed in silence is a defect"""
    row = {'device': 'gpu.0', 'checked': False}
    with pytest.raises(AssertionError): box.answers_for_every_chip({'devices': [{'device': 'cpu.0', 'checked': True}, row]})
    with pytest.raises(box.Skip): box.answers_for_every_chip({'devices': [{**row, 'problem': 'no runtime'}]})
    box.answers_for_every_chip({'devices': [{'device': 'cpu.0', 'checked': True}, {**row, 'problem': 'no runtime'}]})
