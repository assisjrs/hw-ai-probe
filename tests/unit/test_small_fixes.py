"""Small robustness fixes: a /proc that does not exist (macOS), files opened with `with` and utf-8, and the OpenVINO query without exec."""
import ast
import os
import types

from hw_ai_probe import power, processes
from hw_ai_probe.inventory.backends import openvino

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'hw_ai_probe')


def test_parents_without_proc_returns_empty_instead_of_breaking(monkeypatch):
    """where there is no /proc os.listdir raises FileNotFoundError; the defect was the exception reaching the caller"""
    def no_proc(_):
        raise FileNotFoundError('/proc')
    monkeypatch.setattr(processes, 'os', types.SimpleNamespace(name='posix', listdir=no_proc))
    assert processes.parents_of(system='linux') == {}


def test_power_opens_files_with_with_and_utf8():
    """every open() in power.py is inside a `with` and states the encoding: it does not leave the file open or depend on the locale"""
    tree = ast.parse(open(os.path.join(ROOT, 'power.py'), encoding='utf-8').read())
    in_with = {id(i.context_expr) for n in ast.walk(tree) if isinstance(n, ast.With) for i in n.items}
    openings = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, 'id', '') == 'open']
    assert openings, 'the guard went blind: does power.py no longer open files?'
    assert all(id(n) in in_with and any(k.arg == 'encoding' for k in n.keywords) for n in openings)


def test_power_linux_reads_the_source_with_with(tmp_path):
    folder = tmp_path / 'sys' / 'class' / 'power_supply' / 'AC'; folder.mkdir(parents=True)
    (folder / 'type').write_text('Mains\n', encoding='utf-8'); (folder / 'online').write_text('1\n', encoding='utf-8')
    assert power.linux(str(tmp_path) + '/') == 'ac'


def test_openvino_reads_the_gops_without_exec():
    """exec used to read DEVICE_GOPS in the current process; now it is a plain function, the same one the other Python runs as a script"""
    assert 'exec(' not in open(os.path.join(ROOT, 'inventory', 'backends', 'openvino.py'), encoding='utf-8').read()

    class Key:
        def __init__(self, name): self.name = name
        def get_type_name(self): return self.name

    class Core:
        available_devices = ['GPU.0', 'NPU']
        def get_property(self, d, n):
            if d == 'NPU': raise RuntimeError('no DEVICE_GOPS')
            return {Key('f16'): 9216.0, Key('i8'): 18432.0}
    module = types.SimpleNamespace(Core=Core)
    ctx = types.SimpleNamespace(import_module=lambda name: module)
    r = openvino.capability(ctx)
    assert [x['device'] for x in r] == ['GPU.0'] and r[0]['declared_int8_tops'] == 18.43 and r[0]['declared_fp16_tops'] == 9.22


def test_the_other_python_script_is_the_same_function():
    """DRY: the text that runs in another Python comes from the function code, not from a hand-written copy"""
    assert 'def device_gops' in openvino.GOPS_QUERY and 'print(json.dumps(' in openvino.GOPS_QUERY


def test_a_process_older_than_the_program_is_not_its_child():
    """Windows reuses pids and an orphan keeps the pid of its dead parent: an old process would count as a child of the new program"""
    from hw_ai_probe import processes
    births = {11: 1000.0, 12: 500.0, 13: 1001.0}
    assert processes.tree(10, parents={11: 10, 12: 10, 13: 12, 14: 11}, since=1000.0, born=births.get) == {10, 11, 14}
