"""A machine with a discrete card, an integrated GPU, an NPU and a CPU, and a plugin that never opens a runtime."""
import types

from hw_ai_probe.inventory.common import new_device

INV = {'schema': 'hw-ai-probe/inventory/v3', 'os': {'system': 'Linux', 'release': '1', 'machine': 'x86_64'}, 'devices': [
    new_device('cpu', id='cpu.0', name='Fake CPU', backends=[{'name': 'fake', 'device': 'CPU'}]),
    new_device('gpu', id='gpu.0', name='Fake Discrete 8G', memory_mb=8192, backends=[{'name': 'fake', 'index': 0}]),
    new_device('gpu', id='gpu.1', name='Fake Integrated', memory_mb=128, shared_memory=True, backends=[{'name': 'fake', 'device': 'GPU.0'}]),
    new_device('npu', id='npu.0', name='Fake NPU', backends=[])], 'memory': {'memory_mb': 32768, 'modules': []}, 'disks': [], 'audio': [], 'warnings': []}
QUIET = {'temperatures_fn': lambda: [{'device': 'cpu.0', 'temperature_c': 50.0}, {'device': 'gpu.0', 'temperature_c': 61.0}],
         'power_source_fn': lambda: 'ac', 'power_profile_fn': lambda: ('balanced', 'power_plan')}


def plugin(command=lambda ctx, target, job, args: ['run', str(target), *args]):
    return {'fake': types.SimpleNamespace(JOBS={}, job_command=command)}
