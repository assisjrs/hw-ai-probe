"""The parts of the black-smoke smoke test that a run on one machine does not show: what counts as failed, what is hidden from the summary, what
is a difference between two versions (ADR-0032)"""
import importlib.util, json, os, pathlib, re, signal, subprocess, sys, time

import pytest

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'hw_ai_probe', 'smoke.py')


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
    monkeypatch.setattr(smoke.os.path, 'expanduser', lambda p: 'C:\\Users\\maria'); monkeypatch.setattr(smoke.platform, 'node', lambda: 'DESK-9'); monkeypatch.setattr(smoke.getpass, 'getuser', lambda: 'maria')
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


class _Installed:
    """an installed library that answers with fake data: {first words of a command or of a piece of Python: its answer}"""
    def __init__(self, devices, **answers): self.devices, self.answers = devices, answers
    def run(self, *args): return 0, json.dumps(self.answers['rows']), '', b''
    def data(self, *args): return [r for r in self.answers['rows'] if r['device'] in args]
    def api(self, code, *args): return self.answers['readings']
    def obeys(self, data, output): pass


def _chip(name, slot=None, **backends):
    return {'id': name, 'type': name.split('.')[0], 'shared_memory': False, 'raw': {'pci_slot': slot}, 'backends': [{'name': b, **where} for b, where in backends.items()]}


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


@pytest.mark.parametrize('screen, chip_type, shared, result', [('off', 'gpu', True, 'skip'), ('on', 'gpu', True, 'fail'), ('off', 'gpu', False, 'fail'), ('off', 'npu', True, 'fail')])
def test_an_integrated_gpu_at_0_with_the_screen_off_is_not_a_failure(smoke, monkeypatch, screen, chip_type, shared, result):
    """Windows gives 0% to a busy integrated GPU while the screen is off: on a laptop with the lid closed a sane version was failed"""
    monkeypatch.setattr(smoke.sys, 'platform', 'win32'); chip = {**_chip(f'{chip_type}.0', openvino={}), 'shared_memory': shared}
    lib = _Installed([chip], rows=[], readings=screen)
    def load(lib, name, look, *more): lib.answers['rows'] = [{'device': name, 'pid': 2, 'utilization_pct': 0.0}]; look(); lib.answers['rows'] = []; return True
    monkeypatch.setattr(smoke, 'under_load', load)
    with pytest.raises(smoke.Skip if result == 'skip' else AssertionError, match=f'{chip_type}.0'): smoke.program_at_work(lib)


@pytest.mark.parametrize('usage, result', [([None, None], 'skip'), ([None, 3.0], 'fail'), ([None, 97.0], None)])
def test_a_card_that_does_not_tell_its_usage_is_skipped(smoke, monkeypatch, usage, result):
    """a virtual or a partitioned card has no usage to read: unknown is not 0%"""
    lib = _Installed([_chip('gpu.0', cuda={'index': 0})], rows=[])
    def load(lib, chip, look, *more):
        for u in usage: lib.answers['rows'] = [{'device': chip, 'utilization_pct': u}]; look()
        return True
    monkeypatch.setattr(smoke, 'under_load', load)
    if result is None: smoke.cuda_usage(lib)
    else:
        with pytest.raises(smoke.Skip if result == 'skip' else AssertionError, match='gpu.0'): smoke.cuda_usage(lib)


def test_the_programs_it_runs_leave_their_files_in_the_folder_that_goes(smoke, tmp_path):
    """a runtime that dies in the middle leaves its temporary files: outside the work folder nobody would remove them"""
    lib = smoke.Library(sys.executable, tmp_path / 'work')
    made = pathlib.Path(lib.api('import tempfile\nprint(json.dumps(tempfile.mkdtemp()))'))
    assert made.is_dir() and (tmp_path / 'work').resolve() in made.resolve().parents


def test_a_check_that_fails_under_load_does_not_leave_the_job_running(smoke, monkeypatch, tmp_path):
    """the job would keep the chip busy, and the folder in use, after the end of the test"""
    started = []; real = smoke.subprocess.Popen
    def popen(command, **options): started.append(real([sys.executable, '-c', 'import time; time.sleep(60)'], **options)); return started[0]
    monkeypatch.setattr(smoke.subprocess, 'Popen', popen); lib = smoke.Library(sys.executable, tmp_path / 'work')
    def look(): raise AssertionError('broken')
    with pytest.raises(AssertionError, match='broken'): smoke.under_load(lib, 'gpu.0', look)
    assert started[0].returncode is not None


class _Fake(_Installed):
    """what run() makes of a Python: an installed library with one chip, that leaves a file behind"""
    version, files = '9.9.9', [['hw_ai_probe/a.py', 'AAA', 'AAA'], ['hw_ai_probe/b.py', 'BBB', None]]
    def __init__(self, python, work, config=None):
        super().__init__([{**_chip('cpu.0'), 'name': 'Some CPU'}]); self.config = config; self.work = pathlib.Path(work); self.work.mkdir(); (self.work / 'left').write_text('x')


def _run(smoke, monkeypatch, *functions, **options):
    monkeypatch.setattr(smoke, 'Library', _Fake); monkeypatch.setattr(smoke, 'PROMISES', [('0.1.0', f.__name__, f, f.__name__ == 'slow') for f in functions])
    return smoke.run(sys.executable, **options)


def test_the_result_follows_the_contract_and_nothing_stays(smoke, monkeypatch, system_temp):
    """it is what `run smoke-test -o json` gives; a check that needs time runs only when asked"""
    from hw_ai_probe import contract
    def good(lib): pass
    def broken(lib): raise AssertionError(f'see {lib.work}')
    def absent(lib): raise smoke.Skip('no card')
    def slow(lib): pass
    seen = []; d = _run(smoke, monkeypatch, good, broken, absent, slow, show=lambda r, position, total: seen.append((r['check'], position, total)))
    assert contract.validate(d, 'run smoke-test') == [] and (d['passed_count'], d['failed_count'], d['skipped_count']) == (1, 1, 1)
    assert seen == [('good', 1, 3), ('broken', 2, 3), ('absent', 3, 3)] and str(system_temp) not in json.dumps(d) and d['hint'] is None
    assert (d['file_count'], d['intact_file_count'], d['devices']) == (2, 1, [{'device': 'cpu.0', 'name': 'Some CPU'}]) and os.listdir(system_temp) == []
    assert _run(smoke, monkeypatch, good, slow, heavy=True)['passed_count'] == 2


def test_a_folder_that_could_not_be_removed_is_told(smoke, monkeypatch, system_temp):
    """a program still holding a file on Windows: the folder stays, and saying nothing would leave it there for good"""
    real = smoke.tempfile.TemporaryDirectory
    class Held(real):
        def cleanup(self): self._finalizer.detach()
    monkeypatch.setattr(smoke.tempfile, 'TemporaryDirectory', Held)
    d = _run(smoke, monkeypatch, lambda lib: None); [left] = os.listdir(system_temp); assert left in d['hint']


def test_another_version_than_the_expected_fails(smoke, monkeypatch):
    """a deployment that installed the wrong one: its promises are the ones of the version that should be there"""
    d = _run(smoke, monkeypatch, expected='9.9.8'); assert d['failed_count'] == 1 and 'found 9.9.9' in d['checks'][0]['detail']
    assert _run(smoke, monkeypatch, expected='9.9.9')['passed_count'] == 1


def test_a_library_in_the_folder_of_the_user_is_found(smoke, monkeypatch, tmp_path):
    """pip installs there by itself when the system folder is not writable; an isolated Python does not look there, and the test said that nothing was installed"""
    monkeypatch.setenv('PYTHONUSERBASE', str(tmp_path / 'user')); python = getattr(sys, '_base_executable', sys.executable)       # a venv has no user folder
    where = subprocess.run([python, '-c', 'import site; print(site.getusersitepackages())'], capture_output=True, text=True, check=True).stdout.strip()
    (pathlib.Path(where) / 'only_the_user_has_it').mkdir(parents=True); (pathlib.Path(where) / 'only_the_user_has_it' / '__init__.py').write_text('')
    assert smoke.Library(python, tmp_path / 'work').api('import only_the_user_has_it as m\nprint(json.dumps(m.__name__))') == 'only_the_user_has_it'


def test_a_user_without_a_name_is_no_problem(smoke, monkeypatch):
    """a container that runs as a number: Python has no name to give, and the test ended before its first check"""
    def nameless(): raise OSError('No username set in the environment')
    monkeypatch.setattr(smoke.getpass, 'getuser', nameless); assert smoke.cleaner()('all fine') == 'all fine'


PARENT = """import pathlib, subprocess, sys, time
child = subprocess.Popen([sys.executable, '-c', 'import sys, time, pathlib; f = pathlib.Path(sys.argv[1])\\nfor i in range(600): f.write_text(str(i)); time.sleep(.1)', sys.argv[1]], start_new_session=True)
time.sleep(60)"""


def _still_writes(beat):
    """whether the program that writes this file is alive; it writes ten times a second"""
    before = beat.read_text(); time.sleep(.6); return beat.read_text() != before


@pytest.mark.parametrize('proc', [True, False])
def test_a_command_past_its_time_ends_with_everything_it_started(smoke, monkeypatch, tmp_path, proc):
    """the program of a benchmark has a session of its own: ending only the command would leave it on the chip. Without /proc (macOS) the children come
    from ps, which did not end while the command was stopped"""
    if not proc:
        if os.name == 'nt': pytest.skip('Windows ends the tree by itself')
        monkeypatch.setattr(smoke, 'has_proc', lambda: False)
    beat = tmp_path / 'beat'; lib = smoke.Library(sys.executable, tmp_path / 'work')
    with pytest.raises(subprocess.TimeoutExpired): lib.process([sys.executable, '-c', PARENT, str(beat)], timeout=3)
    assert beat.exists() and not _still_writes(beat)


@pytest.mark.skipif(os.name == 'nt', reason='Windows gives no notice to a program that is ended')
def test_a_request_to_end_leaves_nothing(tmp_path, system_temp):
    """a deployment that gives up on the test: the folder and the programs it runs go too"""
    beat = tmp_path / 'beat'; code = f"""import runpy, sys
m = runpy.run_path({PATH!r}); g = m['main'].__globals__
class Slow(m['Library']):
    version = '9.9.9'
g['Library'] = Slow; g['PROMISES'][:] = [('0.1.0', 'slow', lambda lib: lib.process([sys.executable, '-c', {PARENT!r}, {str(beat)!r}]), False)]
sys.exit(m['main']([]))"""
    p = subprocess.Popen([sys.executable, '-c', code], stdout=subprocess.DEVNULL); limit = time.time() + 30
    while not (beat.exists() and beat.read_text()) and time.time() < limit: time.sleep(.1)
    p.send_signal(signal.SIGTERM); assert p.wait(30) == 128 + signal.SIGTERM and os.listdir(system_temp) == [] and not _still_writes(beat)


def test_a_library_that_hangs_at_the_end_does_not_lose_the_report(smoke, monkeypatch):
    """the result is most needed exactly when the library does not answer"""
    class Hanging(_Fake):
        @property
        def devices(self): raise subprocess.TimeoutExpired('get devices', 180)
        @devices.setter
        def devices(self, value): pass
        @property
        def files(self): raise subprocess.TimeoutExpired('files', 180)
    monkeypatch.setattr(smoke, 'Library', Hanging); monkeypatch.setattr(smoke, 'PROMISES', [('0.1.0', 'devices', lambda lib: lib.devices, False)])
    d = smoke.run(sys.executable); assert d['failed_count'] == 1 and (d['devices'], d['file_count'], d['fingerprint']) == ([], 0, None)


def test_a_process_without_its_card_fails_without_its_name(smoke):
    """the result is made to be pasted in public"""
    process = {'pid': 7, 'name': 'secret.exe', 'device': None}; lib = _Installed([_chip('gpu.0')], readings=[{'processes': [process]}, {'processes': [{**process, 'device': 'gpu.9'}]}])
    with pytest.raises(AssertionError, match='gpu.9') as e: smoke.card_of_each_process(lib)
    assert 'secret' not in str(e.value)


@pytest.mark.parametrize('code, checks, left, good', [(1, ['PASS', 'FAIL', 'SKIP'], [], True), (0, ['PASS', 'FAIL', 'SKIP'], [], False), (1, ['PASS', 'PASS', 'SKIP'], [], False),
                                                      (1, ['PASS', 'FAIL', 'SKIP'], ['hw-ai-probe-smoke-x'], False)])
def test_the_command_of_the_smoke_test_must_tell_a_failure_and_leave_nothing(smoke, code, checks, left, good):
    """a published command that approves everything, or leaves its folder behind, would itself be approved"""
    class Lib(_Installed):
        def data(self, *args): return [{'verb': 'run', 'resource': 'smoke-test'}]
        def refuses(self, *args, says=''): pass
    lib = Lib([], readings=[code, {'checks': [{'status': s} for s in checks]}, left])
    if good: smoke.smoke_test_command(lib)
    else:
        with pytest.raises(AssertionError): smoke.smoke_test_command(lib)
