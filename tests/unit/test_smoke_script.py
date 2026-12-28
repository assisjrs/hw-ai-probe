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


def _measured(**rows):
    """the output of a benchmark: {chip: what it did}, 'ok' measured, 'wrong' ran and nothing passed its check, 'none' no runtime"""
    kinds = {'ok': ('x', True, None, None), 'wrong': ('x', False, 'differs from the CPU', None), 'none': (None, False, None, 'no installed runtime')}
    out = {'devices': [], 'tests': []}
    for name, kind in rows.items():
        backend, checked, check, problem = kinds[kind]; device = name.replace('_', '.')
        out['devices'].append({'device': device, 'backend': backend, 'checked': checked, 'check': check, 'problem': problem, 'hint': None})
        if backend: out['tests'].append({'device': device, 'backend': backend, 'checked': checked})
    return out


def test_a_chip_that_gave_no_result_fails_even_when_the_others_answer(smoke):
    """a version that broke the NPU and kept the card working would be approved: the reason it gives does not make it an answer"""
    with pytest.raises(AssertionError, match='npu.0.*differs from the CPU'): smoke.answers_for_every_chip(_measured(cpu_0='ok', gpu_0='ok', npu_0='wrong'), ['cpu.0', 'gpu.0', 'npu.0'])
    d = _measured(gpu_0='ok', npu_0='wrong'); d['tests'].pop(); d['devices'][1].update(check=None, problem='gave no answer (timeout or crash)')
    with pytest.raises(AssertionError, match='npu.0.*timeout or crash'): smoke.answers_for_every_chip(d, ['gpu.0', 'npu.0'])
    smoke.answers_for_every_chip(_measured(cpu_0='ok', gpu_0='ok'), ['cpu.0', 'gpu.0'])


def test_a_chip_without_support_is_skipped_by_name(smoke):
    """nobody can measure it here, so it is not a failure; it is not a silent pass either. A chip that failed wins over it"""
    with pytest.raises(smoke.Skip, match='npu.0: no installed runtime'): smoke.answers_for_every_chip(_measured(cpu_0='ok', npu_0='none'), ['cpu.0', 'npu.0'])
    with pytest.raises(AssertionError, match='gpu.0'): smoke.answers_for_every_chip(_measured(npu_0='none', gpu_0='wrong'), ['gpu.0', 'npu.0'])
    d = _measured(cpu_0='none'); d['devices'][0]['problem'] = None
    with pytest.raises(AssertionError, match='no reason'): smoke.answers_for_every_chip(d, ['cpu.0'])


def test_a_chip_left_out_of_the_answer_fails(smoke):
    """a benchmark that forgets a chip of the inventory has no row to complain about"""
    with pytest.raises(AssertionError, match='npu.0'): smoke.answers_for_every_chip(_measured(cpu_0='ok'), ['cpu.0', 'npu.0'])


def test_some_results_are_enough_and_they_must_be_of_the_runtime_that_counts(smoke):
    """an effect the NPU does not compile, or an int8 that an old card gets wrong, is left out by the library and the rest is an answer;
    what another runtime measured on the same chip is not the answer of the row"""
    d = _measured(npu_0='wrong'); d['tests'].append({'device': 'npu.0', 'backend': 'x', 'checked': True}); smoke.answers_for_every_chip(d, ['npu.0'])
    d['tests'][-1]['backend'] = 'other'
    with pytest.raises(AssertionError): smoke.answers_for_every_chip(d, ['npu.0'])


@pytest.mark.parametrize('row, test_count, lacks', [
    ({'problem': 'not enough free memory for one copy: 900 MB'}, 0, True), ({'problem': 'not enough free commit (memory the system promises to programs) to fill the card'}, 0, True),
    ({'problem': 'the Python of DirectML lacks the module onnx'}, 0, True),
    ({'problem': 'did not work', 'check': 'SSIM; a_qsv: this ffmpeg was built without it; b_qsv: this ffmpeg was built without it'}, 2, True),
    ({'problem': 'did not work', 'check': 'SSIM; a_qsv: this ffmpeg was built without it; b_qsv: cannot open the device'}, 2, False)])
def test_what_the_machine_lacks_is_not_a_failure_of_the_library(smoke, row, test_count, lacks):
    """little free memory or commit, a module or an ffmpeg built without the engine: the runtime is there and the machine still cannot show it.
    One codec missing does not excuse an engine that failed on the others"""
    d = _measured(gpu_0='wrong'); d['devices'][0].update(row); d['tests'] = d['tests'] * test_count
    with pytest.raises(smoke.Skip if lacks else AssertionError): smoke.answers_for_every_chip(d, ['gpu.0'])


def test_each_benchmark_demands_the_chips_it_is_about(smoke):
    """an NPU has no video engine and a chip that uses the RAM has no memory to fill: demanding them would fail a good version"""
    chips = [{'id': 'cpu.0', 'type': 'cpu', 'shared_memory': False, 'memory_mb': None}, {'id': 'gpu.0', 'type': 'gpu', 'shared_memory': False, 'memory_mb': 8188},
             {'id': 'gpu.1', 'type': 'gpu', 'shared_memory': True, 'memory_mb': 18432}, {'id': 'npu.0', 'type': 'npu', 'shared_memory': True, 'memory_mb': None}, {'id': 'disk.0', 'type': 'disk'}]
    everyone = ['cpu.0', 'gpu.0', 'gpu.1', 'npu.0']
    assert {b: smoke.chips_of(b, chips) for b in ('ai', 'image', 'video', 'vram')} == {'ai': everyone, 'image': everyone, 'video': everyone[:3], 'vram': ['gpu.0']}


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


class _Installed:
    """an installed library that answers with fake data: {first words of a command or of a piece of Python: its answer}"""
    def __init__(self, devices, **answers): self.devices, self.answers = devices, answers
    def run(self, *args): return 0, json.dumps(self.answers['rows']), '', b''
    def data(self, *args): return [r for r in self.answers['rows'] if r['device'] in args]
    def api(self, code, *args): return self.answers['readings']
    def obeys(self, data, output): pass


def _chip(name, slot=None, **backends):
    return {'id': name, 'type': name.split('.')[0], 'raw': {'pci_slot': slot}, 'backends': [{'name': b, **where} for b, where in backends.items()]}


def test_two_cards_with_the_same_index_fail(smoke):
    """the benchmark of one card would run on the other: it is what identical cards used to do. OpenVINO calls its index `device`; the same number
    in two runtimes, or a card without an index, is fine"""
    good = [_chip('gpu.0', cuda={'index': 0}, vulkan={'index': 1}), _chip('gpu.1', cuda={'index': 1}, vulkan={}), _chip('gpu.2', vulkan={}, openvino={'device': 'GPU.0'})]
    smoke.one_index_each(_Installed(good))
    for name, where in (('cuda', {'index': 1}), ('openvino', {'device': 'GPU.0'})):
        with pytest.raises(AssertionError, match=name): smoke.one_index_each(_Installed([*good, _chip('gpu.3', **{name: where})]))
    with pytest.raises(smoke.Skip): smoke.one_index_each(_Installed([_chip('cpu.0')]))


def test_a_reading_of_another_card_fails(smoke):
    """the tool of the card and the inventory give the same index to cards in different addresses: the readings are swapped"""
    cards = [_chip('gpu.0', '0000:01:00.0', cuda={'index': 0}), _chip('gpu.1', '0000:02:00.0', cuda={'index': 1})]
    def readings(*slots): return [{'backend': 'cuda', 'index': i, 'pci_slot': s} for i, s in enumerate(slots)]
    smoke.address_of_each_card(_Installed(cards, readings=readings('0000:01:00.0', '0000:02:00.0')))
    with pytest.raises(AssertionError, match='gpu.0'): smoke.address_of_each_card(_Installed(cards, readings=readings('0000:02:00.0', '0000:01:00.0')))
    for nothing in ([], readings(None, None)):
        with pytest.raises(smoke.Skip): smoke.address_of_each_card(_Installed(cards, readings=nothing))


@pytest.mark.parametrize('name, usage, result', [('gpu.1', [0.0, 31.5], None), ('gpu.1', [0.0, 0.0], AssertionError), ('gpu.1', [None], AssertionError), ('gpu.1', [], AssertionError),
                                                 ('gpu.0', [None], None), ('gpu.0', [0.0], AssertionError)])
def test_the_program_at_work_must_show_in_its_chip(smoke, monkeypatch, name, usage, result):
    """0% in one reading is a moment, 0% in all of them hides who keeps the chip busy. Unknown is an answer only in a card with CUDA, whose load
    the Windows counters may not see. The program that was already there does not count"""
    monkeypatch.setattr(smoke.sys, 'platform', 'win32'); chip = _chip(name, **({'cuda': {'index': 0}} if name == 'gpu.0' else {'openvino': {'device': 'GPU.1'}}))
    old = {'device': name, 'pid': 1, 'utilization_pct': 90.0}; lib = _Installed([_chip('cpu.0'), chip], rows=[old])
    def load(lib, chip, look, *more):
        for u in usage: lib.answers['rows'] = [old, {'device': chip, 'pid': 2, 'utilization_pct': u}]; look()
        return True
    monkeypatch.setattr(smoke, 'under_load', load)
    if result is None: smoke.program_at_work(lib)
    else:
        with pytest.raises(result, match=name): smoke.program_at_work(lib)


def test_a_chip_that_could_not_be_loaded_is_skipped_by_name(smoke, monkeypatch):
    """without a load there is no program to look for: neither a failure of the library nor a silent pass"""
    monkeypatch.setattr(smoke.sys, 'platform', 'win32'); monkeypatch.setattr(smoke, 'under_load', lambda *a: False)
    with pytest.raises(smoke.Skip, match='npu.0'): smoke.program_at_work(_Installed([_chip('npu.0')], rows=[]))
    monkeypatch.setattr(smoke.sys, 'platform', 'linux')
    with pytest.raises(smoke.Skip, match='Windows'): smoke.program_at_work(_Installed([_chip('npu.0')], rows=[]))
