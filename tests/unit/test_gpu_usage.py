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


def test_translates_nvidia_smi(nvidia_smi):
    from hw_ai_probe import gpu_usage
    nvidia_smi.apps = '1234, 512, C:\\\\x\\\\python.exe\n999, [N/A], app.exe\n'; nvidia_smi.gpu = '2048, 8188, 35\n'
    assert gpu_usage.read_now() == {'processes': [{'pid': 1234, 'memory_used_mb': 512, 'name': 'python.exe'}, {'pid': 999, 'memory_used_mb': None, 'name': 'app.exe'}],
                                   'memory_used_mb': 2048, 'memory_mb': 8188, 'utilization_pct': 35}     # the usage %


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
