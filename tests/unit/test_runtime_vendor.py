"""On its own the library measures a chip only with the runtimes made for it (ADR-0035): OpenVINO lists an NVIDIA card through OpenCL, where its matmuls were
325 to 500 times slower than CUDA's. The card stays in the inventory, the other runtimes measure it, and OpenVINO does only when --backend asks. FAKE data."""
import json
import types

import pytest

from hw_ai_probe import ai, chips, contract
from hw_ai_probe.inventory import backends, common
from hw_ai_probe.inventory.backends import cuda


def card(*names, vendor='NVIDIA', **fields):
    """a discrete card listed by these runtimes"""
    listed = {'cuda': {'name': 'cuda', 'index': 0}, 'directml': {'name': 'directml', 'index': 1}, 'vulkan': {'name': 'vulkan', 'index': 1},
              'openvino': {'name': 'openvino', 'device': 'GPU.1'}, 'rocm': {'name': 'rocm', 'index': 0}}
    return common.new_device('gpu', **{'id': 'gpu.0', 'name': 'Fake Discrete', 'vendor': vendor, 'memory_mb': 8188,
                                       'backends': [listed[n] for n in names], **fields})


def machine(*names, **fields):
    """that card, an integrated Intel GPU and an AMD CPU, both with OpenVINO"""
    igpu = common.new_device('gpu', id='gpu.1', name='Fake iGPU', vendor='Intel Corporation', memory_mb=128, shared_memory=True,
                             backends=[{'name': 'openvino', 'device': 'GPU.0'}])
    cpu = common.new_device('cpu', id='cpu.0', name='Fake CPU', vendor='AuthenticAMD', backends=[{'name': 'openvino', 'device': 'CPU'}])
    return {'devices': [cpu, card(*names, **fields), igpu], 'memory': {'memory_mb': 32000, 'modules': []}}


def measured(inv, answers, **options):
    """(the result, the [(backend, target)] that were started)"""
    calls = []
    def meter(name): return lambda ctx, target, seconds: calls.append((name, target)) or answers.get(name)
    r = ai.measure(inv, None, meters={n: meter(n) for n in ('cuda', 'directml', 'openvino', 'vulkan')}, declared_from=lambda inv: [],
                   temperatures_fn=lambda: [], **options)
    return r, calls


GOOD = {'int8_tops': 2.0, 'fp16_tops': 1.0, 'memory_bandwidth_gb_s': 50.0, 'precision': 'f16', 'check': 'ok', 'tests': [],
        'checked': {'int8': True, 'fp16': True, 'bandwidth': True}}


def test_the_ai_benchmark_does_not_start_openvino_on_an_nvidia_card():
    """one fp16 matmul of an MX450 through OpenVINO took 151.8 s; the other runtimes still measure the card, and OpenVINO still
    measures the integrated Intel GPU and a CPU of any vendor"""
    r, calls = measured(machine('cuda', 'directml', 'openvino', 'vulkan'), {n: GOOD for n in ('cuda', 'directml', 'openvino')})
    assert calls == [('openvino', 'CPU'), ('cuda', 0), ('directml', 1), ('vulkan', 1), ('openvino', 'GPU.0')]
    assert [x['backend'] for x in r['devices']] == ['openvino', 'cuda', 'openvino'] and contract.validate(r, 'run benchmark ai') == []


def test_the_card_known_only_by_its_pci_model_is_recognized():
    """Linux without lspci gives no vendor: the PCI id of the model says it"""
    _, calls = measured(machine('cuda', 'openvino', vendor=None, model='pci:10de:1f97'), {'cuda': GOOD})
    assert ('cuda', 0) in calls and ('openvino', 'GPU.1') not in calls


def test_a_card_only_openvino_lists_says_which_runtimes_would_measure_it():
    """without another runtime the row of the card stays, with a problem and a hint: what to install, and how to measure it anyway"""
    r, calls = measured(machine('openvino'), {'openvino': GOOD}, devices=['gpu.0'])
    row = r['devices'][0]
    assert calls == [] and row['device'] == 'gpu.0' and row['backend'] is None and row['problem']
    assert 'install cuda or directml' in row['hint'] and '--backend openvino' in row['hint'] and 'pip install openvino' not in row['hint']


@pytest.mark.parametrize('names', [('cuda', 'openvino'), ('openvino', 'vulkan')])
def test_a_card_that_could_not_be_measured_is_not_told_to_install_openvino(names):
    r, _ = measured(machine(*names), {}, devices=['gpu.0'])
    hint = r['devices'][0]['hint']
    assert 'cuda' in hint.lower() and 'install openvino' not in hint.lower() and '--backend openvino' in hint


def test_asking_for_openvino_measures_the_card_and_warns():
    """a machine with only OpenVINO can still measure the card: the numbers come, with a hint that they do not represent it"""
    r, calls = measured(machine('cuda', 'openvino'), {'openvino': GOOD}, backends=['openvino'])
    assert calls == [('openvino', 'CPU'), ('openvino', 'GPU.1'), ('openvino', 'GPU.0')]
    cpu, gpu, igpu = r['devices']
    assert gpu['backend'] == 'openvino' and gpu['int8_tops'] == 2.0 and 'do not represent' in gpu['hint'] and '--backend cuda' in gpu['hint']
    assert cpu['hint'] is None and igpu['hint'] is None and contract.validate(r, 'run benchmark ai') == []
    alone, _ = measured(machine('openvino', vendor='Advanced Micro Devices, Inc.'), {'openvino': GOOD}, backends=['openvino'], devices=['gpu.0'])
    hint = alone['devices'][0]['hint']
    assert 'do not represent' in hint and 'install directml' in hint and 'cuda' not in hint


def test_a_card_that_keeps_another_runtime_has_no_warning():
    """asked for both, the row keeps CUDA's numbers, which do represent the card"""
    better = {**GOOD, 'int8_tops': 20.0, 'fp16_tops': 10.0}
    r, _ = measured(machine('cuda', 'openvino'), {'cuda': better, 'openvino': GOOD}, backends=['cuda', 'openvino'], devices=['gpu.0'])
    assert r['devices'][0]['backend'] == 'cuda' and r['devices'][0]['hint'] is None


def test_the_command_takes_openvino_for_the_card_when_asked(monkeypatch, capsys):
    """--backend openvino on the card is not an error; on a card with only OpenVINO, asking for CUDA says how it can be measured"""
    from hw_ai_probe import __main__ as main
    monkeypatch.setattr(ai, 'measure', lambda *a, **k: {'asked': k['backends'], 'devices': []})
    inv = machine('openvino')
    run = lambda backend: main.console(collect=lambda: inv).run(['run', 'benchmark', 'ai', 'gpu.0', '--backend', backend, '-o', 'json'])
    assert run('openvino') == 0 and json.loads(capsys.readouterr().out)['asked'] == ['openvino']
    assert run('cuda') == 2
    assert json.loads(capsys.readouterr().out) == {'error': 'gpu.0 is not measured by cuda', 'hint': 'measure it with: --backend openvino'}


def test_an_old_card_is_not_sent_to_openvino():
    """the CUDA hint of a card older than the PyTorch builds suggested '--backend openvino', which is now an error on it"""
    hint = cuda.measure_hint(card('cuda', 'directml', 'openvino', instructions=['sm_35']))
    assert '--backend directml' in hint and 'openvino' not in hint


def test_the_inventory_keeps_openvino_on_the_card_and_says_what_gives_it_a_score():
    """the backends say what lists the chip, and stay; Vulkan measures the bandwidth only, so the card still needs a compute runtime"""
    d = card('openvino', 'vulkan')
    common.give_hints([d], backends.discover())
    assert [b['name'] for b in d['backends']] == ['openvino', 'vulkan']
    assert d['hint'] and 'cuda' in d['hint'] and 'openvino' not in d['hint']


def test_the_other_benchmarks_follow_the_same_rule():
    """concurrency and image: not OpenVINO on their own, OpenVINO with the warning when asked; an entry with no plugin here stays"""
    plugins = {n: types.SimpleNamespace(can_measure=m.can_measure, job_command=lambda ctx, target, job, args, n=n: [n, str(target)])
               for n, m in chips.job_plugins('load').items()}
    both, only = card('cuda', 'openvino'), card('openvino')
    go = lambda d, asked: chips.on_a_runtime(None, d, 'load', plugins, asked, [], lambda cmd, backend, target: {'ran': cmd})
    assert go(both, None) == {'backend': 'cuda', 'ran': ['cuda', '0']}
    asked = go(both, ['openvino'])
    assert asked['ran'] == ['openvino', 'GPU.1'] and 'do not represent' in asked['hint']
    chips.check_backends({'devices': [only]}, ['gpu.0'], plugins, ['openvino'])                 # not an error
    alone = go(only, None)
    assert 'ran' not in alone and alone['problem'] and '--backend openvino' in alone['hint']
    amd = go(card('openvino', vendor='Advanced Micro Devices, Inc.'), None)                      # no runtime here was made for it
    assert amd['problem'] and '--backend openvino' in amd['hint']
    d = card(backends=[{'name': 'openvino', 'device': 'GPU.1'}, {'name': 'other', 'index': 0}])
    assert [b['name'] for b in backends.usable(d)] == ['other']
