"""The parts of the black-smoke smoke test that a run on one machine does not show: what counts as failed, what is hidden from the summary, what
is a difference between two versions (ADR-0032)"""
import hashlib, importlib.util, io, json, os, re, zipfile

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


def _index(smoke, monkeypatch, wheel, sha=None):
    """an index that has one version, 9.9.9, whose wheel is these bytes; any other address answers as PyPI does for what it does not have"""
    def fetch(url):
        if url == 'https://pypi.org/pypi/hw-ai-probe/9.9.9/json':
            return json.dumps({'urls': [{'packagetype': 'sdist'}, {'packagetype': 'bdist_wheel', 'url': 'https://files/w.whl', 'digests': {'sha256': sha or hashlib.sha256(wheel).hexdigest()}}]}).encode()
        if url == 'https://files/w.whl': return wheel
        raise smoke.urllib.error.HTTPError(url, 404, 'Not Found', None, None)
    monkeypatch.setattr(smoke, 'fetch', fetch)


@pytest.fixture
def wheel():
    f = io.BytesIO()
    with zipfile.ZipFile(f, 'w') as z: z.writestr('hw_ai_probe-9.9.9.dist-info/RECORD', 'hw_ai_probe/a.py,sha256=AAA,1\nhw_ai_probe/b.py,sha256=BBB,1\nhw_ai_probe-9.9.9.dist-info/RECORD,,\n')
    return f.getvalue()


def test_a_package_built_from_main_is_not_the_published_one(smoke, monkeypatch, wheel):
    """it has the same version number and agrees with its own record: only the index tells them apart. A file more or less counts too"""
    _index(smoke, monkeypatch, wheel); same = [['hw_ai_probe/b.py', 'BBB'], ['hw_ai_probe/a.py', 'AAA']]
    assert smoke.against_index(same, '9.9.9') == ('same', 'the same files as PyPI')
    for files, name in (([['hw_ai_probe/a.py', 'XXX'], same[0]], 'a.py'), (same[:1], 'a.py'), ([*same, ['hw_ai_probe/new.py', 'N']], 'new.py')):
        state, text = smoke.against_index(files, '9.9.9'); assert state == 'different' and name in text, text


def test_without_the_index_nothing_is_claimed(smoke, monkeypatch, wheel):
    """no network, a version that is not published and a download that arrived broken are "not checked", never "same" nor "different" """
    _index(smoke, monkeypatch, wheel); files = [['hw_ai_probe/a.py', 'AAA']]
    assert smoke.against_index(files, '1.0.0')[0] == 'not checked' and smoke.against_index(files, '9.9.9', ('testpypi',))[0] == 'not checked'
    _index(smoke, monkeypatch, wheel, sha='0' * 64); assert smoke.against_index(files, '9.9.9')[0] == 'not checked'
    def offline(url): raise smoke.urllib.error.URLError('no route')
    monkeypatch.setattr(smoke, 'fetch', offline); assert smoke.against_index(files, '9.9.9')[0] == 'not checked'
