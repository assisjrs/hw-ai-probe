"""Tests never read the real library configuration (~/.hw-ai-probe/config.json: the backend Pythons of this
machine) nor the HW_AI_PROBE_PYTHON_* variables: each test states the configuration it wants."""
import os, shutil, sys, tempfile
import pytest

# tests/guards (the package, no network, contract, vendor-free core, ADRs, CI, cpuid W^X) run first;
# tests/unit (fake data, fast); tests/integration (the real machine: varies per machine, only checks format and verification)
FOLDER = os.path.dirname(os.path.abspath(__file__))
ORDER = ('guards', 'unit', 'integration')
sys.path.insert(0, os.path.join(FOLDER, 'unit'))        # the fake data (test_inv_collect.fake_ctx…) serve all three folders


def pytest_collection_modifyitems(items):
    def folder(item):
        parts = os.path.relpath(str(item.fspath), FOLDER).split(os.sep)
        return ORDER.index(parts[0]) if parts[0] in ORDER else len(ORDER)
    items.sort(key=folder)                                   # stable: inside each folder, the usual order

SOFTWARE = {'index': 0, 'name': 'Basic Render', 'luid': '0x0_0x0', 'dedicated_mb': 0, 'shared_mb': 1, 'software': True}


@pytest.fixture(autouse=True)
def system_temp(monkeypatch, tmp_path_factory):
    """the temporary folder of the system, for a test and its child processes: what a test leaves there goes at its end"""
    folder = tmp_path_factory.mktemp('system_temp'); monkeypatch.setattr(tempfile, 'tempdir', str(folder))
    for k in ('TMPDIR', 'TEMP', 'TMP'): monkeypatch.setenv(k, str(folder))
    yield folder
    shutil.rmtree(folder, ignore_errors=True)


@pytest.fixture(autouse=True)
def no_real_config(monkeypatch, tmp_path, request):
    monkeypatch.setenv('HW_AI_PROBE_CONFIG', str(tmp_path / 'no_config.json'))     # the user configuration stays out in all folders
    for k in [k for k in os.environ if k.startswith('HW_AI_PROBE_PYTHON_')]: monkeypatch.delenv(k)
    if os.sep + 'integration' + os.sep in str(request.node.fspath): return       # integration uses the real sources
    from hw_ai_probe.inventory import dxgi                      # the real adapters of this machine never enter a test
    monkeypatch.setattr(dxgi, 'list_all', lambda: [SOFTWARE])               # a Windows always lists at least the software adapter
    from hw_ai_probe.inventory import dxcore
    monkeypatch.setattr(dxcore, 'list_all', lambda: [])

    from hw_ai_probe.inventory import common as _common   # the real registry also stays out of the tests
    monkeypatch.setattr(_common, '_default_registry', lambda key, value: None); monkeypatch.setattr(_common, '_default_memory', lambda: {})
    from hw_ai_probe.inventory import instructions                 # the real cpuid, cache and core classes too
    monkeypatch.setattr(instructions, 'cpuid', lambda leaf, subleaf=0: None)
    monkeypatch.setattr(_common, '_default_cache', lambda: None); monkeypatch.setattr(_common, '_default_classes', lambda: None)
    from hw_ai_probe import ai                                # the real sensors and power plan of this machine too
    monkeypatch.setattr(ai, '_temperatures', lambda inventory=None: []); monkeypatch.setattr(ai, '_power_profile', lambda: None)
    from hw_ai_probe import screen                            # nor the state of its screen
    monkeypatch.setattr(screen, 'state', lambda: None)
    from hw_ai_probe import custom                            # nor its usage
    monkeypatch.setattr(custom, '_usage', lambda inventory, device=None: [])
