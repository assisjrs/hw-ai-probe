"""Vulkan: `vulkaninfo --summary`, if present. Software GPUs (CPU type, like llvmpipe) do not count.
It also measures the memory bandwidth of each GPU (_measure_vulkan.py, matrix × vector in a compute shader through wgpu), in the
Python that has wgpu and NumPy; it does not measure compute (ADR-0024)."""
import json, os, re

NAME = 'vulkan'
MODULE = 'wgpu'
MEASURES = ('bandwidth',)                 # bandwidth only: no TOPS and no score (ADR-0024)
MEASURED_TYPES = ('gpu',)                 # run benchmark ai: every GPU with a Vulkan driver, of any vendor (no can_measure)
MEASURE_HINT = ('install wgpu and NumPy in a Python environment (pip install wgpu numpy), '
                'then: hw-ai-probe set backend-python vulkan <that python>')
MEASURE_TIME_S = 300                      # bandwidth only: a few matrix × vector sizes
QUERY = ('import importlib.util, json; '
         'print(json.dumps(all(importlib.util.find_spec(m) for m in ("wgpu", "numpy"))))')   # wgpu does not bring NumPy


def _hex4(v):
    return re.sub(r'^0x', '', v.strip().lower()).zfill(4)


def detect(ctx):
    exe = ctx.find('vulkaninfo')
    if not exe: return None
    output = ctx.run_cmd([exe, '--summary'], 30)
    if not output: return None
    out = []
    for m in re.finditer(r'^GPU(\d+):\s*\n((?:[ \t]+.*\n?)+)', output, re.M):
        fields = {k: v.strip() for k, v in re.findall(r'^\s*(\w+)\s*=\s*(.*)$', m.group(2), re.M)}
        kind = fields.get('deviceType', '')
        if not fields.get('deviceName') or 'DEVICE_TYPE_CPU' in kind: continue
        out.append({'type': 'gpu', 'name': fields['deviceName'], 'driver_version': fields.get('driverVersion'),
                    'model': f"pci:{_hex4(fields['vendorID'])}:{_hex4(fields['deviceID'])}" if 'vendorID' in fields and 'deviceID' in fields else None,
                    'shared_memory': 'INTEGRATED' in kind, 'backend': {'name': 'vulkan', 'index': int(m.group(1))}})
    return out or None


def _identity(ctx, index):
    """(PCI model, how many devices of that model come before it) of the Vulkan device `index` of the inventory: the measuring
    process numbers its own devices, so it finds this one by model and order; ('-', 0) when vulkaninfo does not say (the script
    then measures nothing: no guess)"""
    listed = detect(ctx) or []
    me = next((d for d in listed if d['backend']['index'] == index), None)
    if not me or not me.get('model'): return '-', 0
    return me['model'], sum(1 for d in listed if d.get('model') == me['model'] and d['backend']['index'] < index)


def measure(ctx, target, seconds):
    """measures the bandwidth of the Vulkan device `target` in the Python that has wgpu; without that Python or an index, None"""
    if target is None: return None
    py = ctx.python_for(NAME, MODULE, accepts=(QUERY, lambda v: v is True))
    if not py: return None
    from hw_ai_probe import ai
    sizes, no_room = ai.gpu_bandwidth_sizes(ctx, f'Vulkan device {target}')   # built in the host RAM first, above the GPU cache
    if no_room: return no_room
    model, ordinal = _identity(ctx, target)
    script = os.path.join(os.path.dirname(__file__), '_measure_vulkan.py')
    output = ctx.run_cmd([py, '-I', script, str(target), str(seconds), ','.join(str(t) for t in sizes),
                          str(ai.measure_limit_s(MEASURE_TIME_S)), model, str(ordinal)], MEASURE_TIME_S)   # -I and the limit: ADR-0020
    try: answer = json.loads((output or '').strip().splitlines()[-1])
    except (ValueError, IndexError): return {'problem': f'the Vulkan measurement on device {target} gave no answer (timeout or crash)',
                                             'hint': 'run it again; if it repeats, update the GPU driver and wgpu'}
    return {**answer, 'measured': list(MEASURES)} if isinstance(answer, dict) and not answer.get('problem') else answer
