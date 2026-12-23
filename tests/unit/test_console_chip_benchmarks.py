"""The command line of concurrency, image, video and vram: options, errors before measuring, tables and --file."""
import json

import pytest

from chip_fakes import INV
from hw_ai_probe import __main__ as main, chips, concurrency, image, video, vram

MODULES = {'concurrency': concurrency, 'image': image, 'video': video, 'vram': vram}


def run_cmd(capsys, *argv):
    code = main.console(collect=lambda: INV).run(['run', 'benchmark', *argv]); o = capsys.readouterr(); return code, o.out, o.err


@pytest.fixture
def calls(monkeypatch):
    seen = []
    for name, mod in MODULES.items():
        monkeypatch.setattr(mod, 'measure', lambda inv, ctx, ids=None, _n=name, **kw: seen.append((_n, ids, kw)) or {
            'benchmark': _n, 'devices': [{'device': 'gpu.0', 'name': 'x', 'checked': True, 'check': 'long text'}], 'tests': [{'device': 'gpu.0', 'copy_count': 1}],
            'power_source': 'battery', 'checked': True})
    return seen


def test_the_options_reach_the_benchmark(capsys, calls, tmp_path):
    assert run_cmd(capsys, 'concurrency', 'gpu.0', '--copies', '2', '--memory-mb', '5000', '--seconds', '4', '--backend', 'cuda')[0] == 0
    assert run_cmd(capsys, 'vram')[0] == run_cmd(capsys, 'image', '--seconds', '1')[0] == 0
    code, out, err = run_cmd(capsys, 'video', 'cpu.0', 'gpu.0', '--folder', str(tmp_path / 'clips'), '--file', str(tmp_path / 'v.json'))
    assert code == 0 and json.loads((tmp_path / 'v.json').read_text())['benchmark'] == 'video' and 'battery' in err
    assert calls == [('concurrency', ['gpu.0'], {'seconds': 4.0, 'copies': 2, 'memory_mb': 5000, 'backends': ['cuda']}),
                     ('vram', None, {'backends': None}), ('image', None, {'seconds': 1.0, 'backends': None}), ('video', ['cpu.0', 'gpu.0'], {'folder': str(tmp_path / 'clips')})]
    assert 'COPY_COUNT' in out and 'long text' not in out                       # the table has the columns of this benchmark, not the AI ones


@pytest.mark.parametrize('argv,error', [
    (('concurrency', '--copies', '0'), 'invalid --copies: 0'), (('concurrency', '--copies'), 'missing value for --copies'),
    (('concurrency', '--memory-mb', 'x'), 'invalid --memory-mb: x'), (('vram', '--seconds', '1'), '--seconds does not apply to run benchmark vram'),
    (('video', '--backend', 'cuda'), '--backend does not apply to run benchmark video'), (('image', 'gpu.9'), 'unknown device: gpu.9'),
    (('image', '--backend', 'vulkan'), 'unknown backend: vulkan'), (('image', '--folder', 'x'), '--folder does not apply to run benchmark image')])
def test_a_wrong_use_fails_before_measuring(capsys, calls, argv, error):
    code, out, _ = run_cmd(capsys, *argv, '-o', 'json')
    assert code == 2 and json.loads(out)['error'] == error and json.loads(out)['hint'] and calls == []


def test_a_backend_that_does_not_measure_the_chip_is_an_error():
    from chip_fakes import plugin
    from hw_ai_probe.console import Error
    with pytest.raises(Error) as e: chips.check_backends(INV, ['npu.0'], plugin(), ['fake'])
    assert e.value.message == 'npu.0 is not measured by fake'
    with pytest.raises(Error) as e: chips.check_backends(INV, None, plugin(), ['other'])
    assert e.value.message.startswith('no device of this machine is measured by other')
    chips.check_backends(INV, None, plugin(), ['fake'])
