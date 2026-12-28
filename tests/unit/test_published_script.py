"""The comparison of the installed files with the ones of an index: a package built from the repository can have the same version number
and agree with its own record (ADR-0032)"""
import hashlib, importlib.util, io, json, os, zipfile

import pytest

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'smoke', 'published.py')


@pytest.fixture
def published():
    spec = importlib.util.spec_from_file_location('published_script', PATH); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def _index(published, monkeypatch, wheel, sha=None):
    """an index that has one version, 9.9.9, whose wheel is these bytes; any other address answers as PyPI does for what it does not have"""
    def fetch(url):
        if url == 'https://pypi.org/pypi/hw-ai-probe/9.9.9/json':
            return json.dumps({'urls': [{'packagetype': 'sdist'}, {'packagetype': 'bdist_wheel', 'url': 'https://files/w.whl', 'digests': {'sha256': sha or hashlib.sha256(wheel).hexdigest()}}]}).encode()
        if url == 'https://files/w.whl': return wheel
        raise published.urllib.error.HTTPError(url, 404, 'Not Found', None, None)
    monkeypatch.setattr(published, 'fetch', fetch)


@pytest.fixture
def wheel():
    f = io.BytesIO()
    with zipfile.ZipFile(f, 'w') as z: z.writestr('hw_ai_probe-9.9.9.dist-info/RECORD', 'hw_ai_probe/a.py,sha256=AAA,1\nhw_ai_probe/b.py,sha256=BBB,1\nhw_ai_probe-9.9.9.dist-info/RECORD,,\n')
    return f.getvalue()


def test_a_package_built_from_main_is_not_the_published_one(published, monkeypatch, wheel):
    """it has the same version number and agrees with its own record: only the index tells them apart. A file more or less counts too"""
    _index(published, monkeypatch, wheel); same = [['hw_ai_probe/b.py', 'BBB'], ['hw_ai_probe/a.py', 'AAA']]
    assert published.against_index(same, '9.9.9') == ('same', 'the same files as PyPI')
    for files, name in (([['hw_ai_probe/a.py', 'XXX'], same[0]], 'a.py'), (same[:1], 'a.py'), ([*same, ['hw_ai_probe/new.py', 'N']], 'new.py')):
        state, text = published.against_index(files, '9.9.9'); assert state == 'different' and name in text, text


def test_without_the_index_nothing_is_claimed(published, monkeypatch, wheel):
    """no network, a version that is not published and a download that arrived broken are "not checked", never "same" nor "different" """
    _index(published, monkeypatch, wheel); files = [['hw_ai_probe/a.py', 'AAA']]
    assert published.against_index(files, '1.0.0')[0] == 'not checked' and published.against_index(files, '9.9.9', ('testpypi',))[0] == 'not checked'
    _index(published, monkeypatch, wheel, sha='0' * 64); assert published.against_index(files, '9.9.9')[0] == 'not checked'
    def offline(url): raise published.urllib.error.URLError('no route')
    monkeypatch.setattr(published, 'fetch', offline); assert published.against_index(files, '9.9.9')[0] == 'not checked'


def test_only_the_same_files_pass(published, monkeypatch, wheel, capsys):
    """the deployment goes on or stops by the exit code; "not checked" does not approve it"""
    _index(published, monkeypatch, wheel)
    class Installed:
        version, files = '9.9.9', [['hw_ai_probe/a.py', 'AAA', 'AAA'], ['hw_ai_probe/b.py', 'BBB', 'BBB'], ['../bin/hw', 'x', 'x']]
        def __init__(self, *a): pass
    monkeypatch.setattr(published.smoke, 'Library', Installed)
    assert published.main(['pypi']) == 0 and 'same' in capsys.readouterr().out and published.main(['testpypi']) == 1
    Installed.files = [['hw_ai_probe/a.py', 'AAA', 'changed'], Installed.files[1]]; assert published.main(['pypi']) == 1
