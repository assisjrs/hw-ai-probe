"""One copy of the concurrency job on the real CPU, where OpenVINO is installed: the memory asked for is the memory it holds."""
import pytest

from hw_ai_probe import concurrency
from hw_ai_probe.inventory import common
from hw_ai_probe.inventory.backends import openvino

ASKED_MB = 400
RUNTIME_MB = 250                 # what the runtime itself takes, and the last model, past what was asked
NOISE_MB = 100                   # the free RAM of the system, which is what the measure reads, moves with everything else that runs


def test_a_copy_holds_the_memory_asked_for():
    """the CPU keeps every matrix in fp32 and in fp16: counted by their fp16 size, 400 MB asked for took about 1300"""
    ctx = common.Ctx()
    if not openvino._python(ctx): pytest.skip('no Python with OpenVINO on this machine')
    inv = {'os': {}, 'devices': [common.new_device('cpu', id='cpu.0', name='CPU', backends=[{'name': 'openvino', 'device': 'CPU'}])]}
    r = concurrency.measure(inv, ctx, copies=1, seconds=0.2, memory_mb=ASKED_MB); row = r['devices'][0]
    assert row['checked'], row
    assert ASKED_MB - NOISE_MB <= row['copy_memory_mb'] <= ASKED_MB + RUNTIME_MB, row
