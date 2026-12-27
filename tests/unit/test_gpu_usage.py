"""The GPU right now and the process tree. A pure read:
no cache and no file (the program that uses the library shares the reading between processes)."""
import os, types
import pytest


@pytest.fixture
def nvidia_smi(monkeypatch):
    """fake nvidia-smi: the outputs of the two queries (processes and card memory); counts the calls"""
    state = types.SimpleNamespace(apps='', gpu='', calls=0, error=None)
    def fake(cmd, **kw):
        state.calls += 1
        if state.error: raise state.error
        return types.SimpleNamespace(stdout=state.apps if 'compute-apps' in cmd[1] else state.gpu, returncode=0)
    monkeypatch.setattr('subprocess.run', fake)
    return state


CARDS = '2048, 8188, 35, 0, GPU-aa\n100, 24576, 7, 1, GPU-bb\n'                  # two cards: memory, usage, index and uuid


def test_translates_nvidia_smi(nvidia_smi):
    from hw_ai_probe import gpu_usage
    nvidia_smi.apps = '1234, 512, GPU-aa, C:\\\\x\\\\python.exe\n999, [N/A], GPU-aa, app.exe\n'; nvidia_smi.gpu = '2048, 8188, 35, 0, GPU-aa\n'
    where = {'backend': 'cuda', 'index': 0, 'device': None}                             # without an inventory there is no gpu.N to tell
    assert gpu_usage.read_now() == {'processes': [{'pid': 1234, 'memory_used_mb': 512, 'name': 'python.exe', **where},
                                                  {'pid': 999, 'memory_used_mb': None, 'name': 'app.exe', **where}],
                                   'memory_used_mb': 2048, 'memory_mb': 8188, 'utilization_pct': 35}     # the usage %


def test_each_process_says_its_card(nvidia_smi):
    """with two cards nobody could tell where a process was. The one in two cards comes once for each, with the memory it has there"""
    from hw_ai_probe import gpu_usage
    nvidia_smi.apps = '10, 512, GPU-bb, a.exe\n20, 300, GPU-aa, b.exe\n20, 700, GPU-bb, b.exe\n'; nvidia_smi.gpu = CARDS
    r = gpu_usage.read_now()
    assert [(p['pid'], p['index'], p['memory_used_mb']) for p in r['processes']] == [(10, 1, 512), (20, 0, 300), (20, 1, 700)]
    assert (r['memory_used_mb'], r['memory_mb'], r['utilization_pct']) == (2048, 8188, 35)          # still the first card


def test_with_the_inventory_each_process_has_the_device_id(nvidia_smi):
    """gpu.0 is the card with the most memory, not the index 0 of nvidia-smi: the id comes from the backend and the index of the inventory"""
    from hw_ai_probe import gpu_usage
    nvidia_smi.apps = '10, 512, GPU-bb, a.exe\n20, 300, GPU-aa, b.exe\n'; nvidia_smi.gpu = CARDS
    inventory = {'devices': [{'id': 'cpu.0', 'backends': []},
                             {'id': 'gpu.0', 'backends': [{'name': 'vulkan', 'index': 0}, {'name': 'cuda', 'index': 1}]},
                             {'id': 'gpu.1', 'backends': [{'name': 'vulkan', 'index': 1}, {'name': 'cuda', 'index': 0}]}]}
    assert [(p['pid'], p['device']) for p in gpu_usage.read_now(inventory)['processes']] == [(10, 'gpu.0'), (20, 'gpu.1')]


def test_a_process_in_a_card_that_is_not_known_has_no_card(nvidia_smi):
    """a uuid that the cards do not list, and a card that the inventory does not have: unknown (None), never a guess"""
    from hw_ai_probe import gpu_usage
    nvidia_smi.apps = '10, 512, GPU-zz, a.exe\n20, 300, GPU-bb, b.exe\n'; nvidia_smi.gpu = CARDS
    inventory = {'devices': [{'id': 'gpu.0', 'backends': [{'name': 'cuda', 'index': 0}, {'name': 'directml'}]}]}
    assert [(p['index'], p['device']) for p in gpu_usage.read_now(inventory)['processes']] == [(None, None), (1, None)]


def test_the_live_reading_uses_the_same_nvidia_smi_as_the_inventory(monkeypatch):
    """the inventory finds nvidia-smi outside PATH (older drivers); the live reading called the bare name and found nothing"""
    from hw_ai_probe.inventory import common
    from hw_ai_probe.inventory.backends import cuda
    monkeypatch.setenv('ProgramW6432', 'C:\\PF')
    old = os.path.join('C:\\PF', 'NVIDIA Corporation', 'NVSMI', 'nvidia-smi.exe')
    monkeypatch.setattr(common, '_default_find', lambda n: n if n == old else None)
    monkeypatch.setattr(cuda.platform, 'system', lambda: 'Windows')
    called = []
    monkeypatch.setattr('subprocess.run', lambda cmd, **kw: called.append(cmd[0]) or types.SimpleNamespace(stdout='', returncode=0))
    cuda.usage_data()
    assert called and set(called) == {old}


def test_without_nvidia_smi_the_gpu_is_empty(nvidia_smi):
    from hw_ai_probe import gpu_usage
    nvidia_smi.error = FileNotFoundError('nvidia-smi')
    assert gpu_usage.read_now() == {'processes': [], 'memory_used_mb': 0, 'memory_mb': 0, 'utilization_pct': 0}


def test_a_plugin_that_breaks_does_not_take_the_reading_of_the_others(monkeypatch):
    from hw_ai_probe import gpu_usage
    def broken(): raise OSError('the driver is gone')
    row = {'backend': 'good', 'index': 0, 'utilization_pct': 5}
    plugins = [('broken', types.SimpleNamespace(device_usage=broken)), ('good', types.SimpleNamespace(device_usage=lambda: [row]))]
    monkeypatch.setattr(gpu_usage.backends, 'discover', lambda: plugins)
    assert gpu_usage.read_devices() == [row]


def test_nvidia_smi_number_or_none_on_wddm():
    from hw_ai_probe.inventory.backends import cuda
    assert cuda._num('12.7') == 12 and cuda._num('[N/A]') is None


def test_the_reading_stores_nothing(nvidia_smi):
    from hw_ai_probe import gpu_usage
    nvidia_smi.gpu = '300, 8188, 5\n'
    assert gpu_usage.read_now()['memory_used_mb'] == 300 and gpu_usage.read_now()['memory_used_mb'] == 300 and nvidia_smi.calls == 4


def test_parents_has_this_process_and_its_parent():
    from hw_ai_probe import processes
    assert processes.parents_of()[os.getpid()] == os.getppid()


def test_on_macos_the_parents_come_from_ps():
    """macOS has no /proc: the table comes from ps (pid and parent pid, without headers). The defect: it came out empty there"""
    from hw_ai_probe import processes
    table = '    1     0\n  345     1\n 1292   345\nps: a line that is not two numbers\n'
    assert processes.parents_of(system='darwin', ps=lambda: table) == {1: 0, 345: 1, 1292: 345}
    assert processes.parents_of(system='darwin', ps=lambda: None) == {}                      # ps missing or failed
