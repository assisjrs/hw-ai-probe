"""The output contract (hw_ai_probe/contract.json)
states each field, its type and whether it can be null or missing; the names follow the rule (English snake_case, a measurement ends in
its unit). Swapping max_clock_mhz for base_clock_mhz would go unnoticed without this test: here the swap breaks the contract fingerprint."""
import hashlib, json, os

import pytest

from hw_ai_probe import benchmarks, contract, inventory, sentinel, usage

# the fingerprint of each contract version: changed a field without bumping the version (and migrating the stored files)? it breaks here
FINGERPRINTS = {1: '9c65a682b967394b', 2: '6eba5a7b27d072f9',   # 2: temperatures and power profile (ADR-0018), the LLM size band (ADR-0021)
                3: '2db6124e71fc433f',   # 3: the concurrency, vram, image and video benchmarks (ADR-0026 to ADR-0029), the benchmark of a given program (ADR-0030), the screen (ADR-0031), the commit and the processes (ADR-0033)
                4: 'e73cb712d9fc9cce',   # 4: the memory peak of a run (ADR-0034)
                5: '954c67e94e7ed3ee',   # 5: the card of each process (ADR-0040), the programs that use each chip (ADR-0041), the PCI address of each card read (ADR-0042)
                6: 'de31be3bf2072f84'}   # 6: the smoke test (ADR-0045)

CHIP_BENCHMARKS = tuple(f'run benchmark {b}' for b in ('concurrency', 'image', 'video', 'vram'))


def _fingerprint():
    c = contract.load()
    body = json.dumps({k: c[k] for k in ('inventory_schema', 'measurements_schema', 'units', 'types', 'outputs')}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(body.encode('utf-8')).hexdigest()[:16]


def test_the_version_fingerprint_is_pinned():
    c = contract.load()
    assert FINGERPRINTS.get(c['version']) == _fingerprint(), (
        f"the contract changed: bump 'version' (and inventory_schema if the inventory changed), migrate the stored files and pin {_fingerprint()}")


def test_contract_names_follow_the_rule():
    assert contract.naming_errors() == []


def test_inventory_schema_comes_from_the_contract():
    assert inventory.SCHEMA == contract.load()['inventory_schema']


# ---------------- the validator catches what it should (a test that cannot fail is a defect) ----------------


# ---------------- the fake and the real outputs, against the contract ----------------
def test_fake_windows_and_linux_inventories(tmp_path):
    from test_inv_collect import fake_ctx
    from test_inv_sources import _without_cim
    from test_inv_linux import build_fake_linux
    for ctx in (fake_ctx(), _without_cim(), build_fake_linux(tmp_path)):
        assert contract.validate(inventory.collect(ctx), 'inventory') == []


def test_runs_health_and_events(tmp_path):
    log = str(tmp_path / 'runs.jsonl')
    with sentinel.Run(log, 'a', task='t', device='cpu.0', expected_s=5) as e: e.heartbeat('ok')
    try:
        with sentinel.Run(log, 'b') as e: raise RuntimeError('CUDA out of memory')
    except RuntimeError: pass
    from hw_ai_probe import __main__ as main
    for args, command in ((['get', 'runs'], 'get runs'), (['get', 'health'], 'get health'), (['logs', 'run', 'a'], 'logs run'),
                       (['logs', 'run', 'b'], 'logs run')):                  # a finished fine (end event), b with an error
        import io
        buf = io.StringIO(); assert main.console().run(args + ['--log', log, '-o', 'json'], output=buf) == 0
        output = json.loads(buf.getvalue())
        assert contract.validate(output, command) == [], command


def test_the_measurements_file_and_each_measurement(tmp_path):
    from hw_ai_probe import measurements
    path = str(tmp_path / 'measurements.json')
    measurements.write(path, {'tasks': {'whisper': {'gpu.0': {'value': 47.4, 'unit': 'x realtime', 'quality': 'ok', 'checked': True,
                                                          'measured_at': measurements.now(), 'source': 'bench'}}}})
    d = measurements.load(path)
    assert d['schema'] == contract.load()['measurements_schema'] and contract.validate(d, 'measurements file') == []
    assert all(contract.validate(m, 'measure') == [] for t in d['tasks'].values() for m in t.values())


def test_the_python_api_for_gpu_usage(monkeypatch):
    from hw_ai_probe import gpu_usage
    from hw_ai_probe.inventory.backends import cuda
    import types
    monkeypatch.setattr('subprocess.run', lambda cmd, **kw: types.SimpleNamespace(
        stdout='123, 512, GPU-aa, python.exe\n' if 'compute-apps' in cmd[1] else ('2048, 8188, 35, 0, GPU-aa\n' if 'uuid' in cmd[1] else '0, Fake A, 35, 2048, 8188, 53, 2010\n'),
        returncode=0))
    assert contract.validate(cuda.device_usage(), 'python: gpu_usage.read_devices()') == []
    now = gpu_usage.read_now({'devices': [{'id': 'gpu.0', 'backends': [{'name': 'cuda', 'index': 0}]}]})
    assert now['processes'][0]['device'] == 'gpu.0' and contract.validate(now, 'python: gpu_usage.read_now()') == []
    assert contract.validate(gpu_usage.read_now(), 'python: gpu_usage.read_now()') == []
    assert contract.validate(gpu_usage.EMPTY_ROW, 'python: gpu_usage.read_now()') == []


def test_explain_fields_exist_in_the_contract():
    from hw_ai_probe import __main__ as main
    con = main.console()
    for resource, output in (('devices', 'get devices'), ('usage', 'get usage'), ('processes', 'get processes'), ('device-processes', 'get device-processes'), ('capability', 'get capability'),
                           ('benchmark', 'run benchmark memory'), ('runs', 'get runs'), ('health', 'get health'),
                           ('config', 'get config'), ('skill', 'get skill'), ('smoke-test', 'run smoke-test')):
        combined = {'benchmark': ('run benchmark disk', 'run benchmark ai', 'run benchmark custom', *CHIP_BENCHMARKS), 'runs': ('logs run',),
                    'devices': ('inventory', 'scan devices --file')}.get(resource, ())   # explain joins the commands of the resource
        fields = contract.fields(output).union(*(contract.fields(j) for j in combined))
        leftover = set(con.explain(resource)['fields']) - fields
        assert not leftover, (resource, leftover)


def test_every_output_field_has_an_explain_entry():
    """explain usage once showed up without 'name', and explain devices without what scan devices returns (os, memory, disks,
    audio…): every contract field of an output has its own line in explain"""
    from hw_ai_probe import __main__ as main
    con = main.console()
    for resource, outputs in (('devices', ('get devices', 'inventory', 'scan devices --file')), ('usage', ('get usage',)), ('processes', ('get processes',)),
                            ('device-processes', ('get device-processes',)),
                            ('capability', ('get capability',)), ('runs', ('get runs', 'logs run')), ('health', ('get health',)), ('config', ('get config',)), ('skill', ('get skill',)), ('smoke-test', ('run smoke-test',)),
                            ('benchmark', ('run benchmark memory', 'run benchmark disk', 'run benchmark ai', 'run benchmark custom', *CHIP_BENCHMARKS))):
        missing = set().union(*(contract.fields(s) for s in outputs)) - set(con.explain(resource)['fields'])
        assert not missing, (resource, missing)

