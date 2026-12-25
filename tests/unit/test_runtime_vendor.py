"""A runtime measures only the chips it was made for (ADR-0034): OpenVINO lists an NVIDIA card through OpenCL, where its matmuls were
325 to 500 times slower than CUDA's. The card stays in the inventory, and the other runtimes measure it. FAKE data."""
import json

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
    """without another runtime the row of the card stays, with a problem and a hint that does not send the person back to OpenVINO"""
    r, calls = measured(machine('openvino'), {'openvino': GOOD}, devices=['gpu.0'])
    row = r['devices'][0]
    assert calls == [] and row['device'] == 'gpu.0' and row['backend'] is None and row['problem']
    assert 'cuda' in row['hint'] and 'openvino' not in row['hint'].lower()


@pytest.mark.parametrize('names', [('cuda', 'openvino'), ('openvino', 'vulkan')])
def test_the_hint_of_a_card_that_could_not_be_measured_does_not_name_openvino(names):
    r, _ = measured(machine(*names), {}, devices=['gpu.0'])
    hint = r['devices'][0]['hint']
    assert 'cuda' in hint.lower() and 'openvino' not in hint.lower()


def test_asking_for_openvino_leaves_the_card_out():
    """--backend openvino without names measures the chips OpenVINO measures; the card was not asked for, so it has no row"""
    r, calls = measured(machine('cuda', 'openvino'), {'openvino': GOOD}, backends=['openvino'])
    assert [x['device'] for x in r['devices']] == ['cpu.0', 'gpu.1'] and calls == [('openvino', 'CPU'), ('openvino', 'GPU.0')]


def test_asking_for_openvino_on_the_card_by_name_is_an_error_before_measuring(monkeypatch, capsys):
    """it would answer 0 with no row and no reason; the hint names only the runtimes that measure the card"""
    from hw_ai_probe import __main__ as main
    monkeypatch.setattr(ai, 'measure', lambda *a, **k: pytest.fail('nothing may be measured'))
    inv = machine('cuda', 'directml', 'openvino')
    assert main.console(collect=lambda: inv).run(['run', 'benchmark', 'ai', 'gpu.0', '--backend', 'openvino', '-o', 'json']) == 2
    assert json.loads(capsys.readouterr().out) == {'error': 'gpu.0 is not measured by openvino', 'hint': 'measure it with: --backend cuda,directml'}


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
    """concurrency and image already left the card out of OpenVINO; a runtime without a plugin here is not refused"""
    found = [b for b, _, _ in chips.runtimes_of(card('cuda', 'openvino'), chips.job_plugins('load'))]
    assert found == ['cuda']
    d = card('openvino', backends=[{'name': 'openvino', 'device': 'GPU.1'}, {'name': 'other', 'index': 0}])
    assert [b['name'] for b in backends.usable(d)] == ['other']
