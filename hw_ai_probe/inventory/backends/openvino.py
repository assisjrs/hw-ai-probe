"""OpenVINO: lists its devices (CPU, GPU.n, NPU) with full name, integrated/discrete type and precisions. If the module imports
here, it asks directly; if not, and HW_AI_PROBE_PYTHON_OPENVINO points to another Python (OpenVINO in an environment of its own), it asks
there, in a separate process. With neither, the plugin disappears."""
import inspect, json, os, re, sys

from hw_ai_probe.inventory import common

NAME = 'openvino'
INDEXED = True                             # it finds a card by its name ('GPU.1'): without it, it cannot tell which card to run on
MEASURED_TYPES = ('cpu', 'gpu', 'npu')     # run benchmark ai: its CPU, GPU and NPU devices
JOBS = {'load': '_load_openvino.py', 'image': '_image_openvino.py'}   # the other benchmarks: the script of each job
MODULE = 'openvino'
MEASURE_HINT = ('install OpenVINO and NumPy in a Python environment (pip install openvino numpy), then: '
                'hw-ai-probe set backend-python openvino <that python>')
PRECISIONS = ('fp32', 'fp16', 'bf16', 'int8', 'int4')
OTHER_PYTHON_TIMEOUT_S = 120
QUIET_ENV = {'OPENVINO_TELEMETRY_OPTOUT': '1'}   # importing openvino sends usage events to an analytics server; this is its opt-out (ADR-0023)

# what runs in the other Python: the same query, as JSON (the last line of the output)
QUERY = r'''
import json, openvino
core = openvino.Core(); out = []
def prop(d, n):
    try: return core.get_property(d, n)
    except Exception: return None
def address(d):
    p = prop(d, 'DEVICE_PCI_INFO')
    return [p.domain, p.bus, p.device, p.function] if p else None
for d in core.available_devices:
    out.append({'device': d, 'pci': address(d), 'name': prop(d, 'FULL_DEVICE_NAME'), 'capabilities': [str(c) for c in (prop(d, 'OPTIMIZATION_CAPABILITIES') or [])],
                'device_type': str(prop(d, 'DEVICE_TYPE'))})
print(json.dumps(out))
'''


def _prop(core, device, name):
    try: return core.get_property(device, name)
    except Exception: return None                                   # noqa: BLE001 — not every device has every property


def _address(core, device):
    """[domain, bus, device, function], or None in a version that does not say it"""
    p = _prop(core, device, 'DEVICE_PCI_INFO')
    return [p.domain, p.bus, p.device, p.function] if p else None


def _raw_here(mod):
    try:
        core = mod.Core()
        return [{'device': d, 'pci': _address(core, d), 'name': _prop(core, d, 'FULL_DEVICE_NAME'), 'capabilities': _prop(core, d, 'OPTIMIZATION_CAPABILITIES') or [],
                 'device_type': _prop(core, d, 'DEVICE_TYPE')} for d in core.available_devices]
    except Exception: return None                                   # noqa: BLE001


def _raw_in_other_python(ctx):
    """in the Python that has OpenVINO (the variable, the library configuration or the search: common.Ctx.python_for)"""
    r = ctx.in_other_python(NAME, 'openvino', QUERY, OTHER_PYTHON_TIMEOUT_S)
    return r if isinstance(r, list) else None


PCI_VENDOR = '8086'


def _is_intel(d):
    if d.get('vendor'): return 'intel' in d['vendor'].lower()
    model = (d.get('model') or '').lower()
    return model.startswith(f'pci:{PCI_VENDOR}:') or bool(re.search(r'\bintel\b', d.get('name') or '', re.I))


def hint(d):
    """what to install when the Intel device has no backend"""
    if not _is_intel(d): return None
    return 'install OpenVINO (pip install openvino) in a Python environment, then: hw-ai-probe set backend-python openvino <that python>'


def can_measure(d):
    """OpenVINO runs on x86 CPUs of any vendor and on Intel GPUs and NPUs"""
    return d['type'] == 'cpu' or _is_intel(d)


def _slot(address):
    """the PCI address as Linux writes it, or None. All zeros, when the driver does not know it, match no card"""
    if not address: return None
    domain, bus, device, function = address
    return common.pci_slot(domain << common.BUS_BITS | bus, device, function)


def detect(ctx):
    mod = ctx.import_module('openvino')
    raw_data = _raw_here(mod) if mod is not None else _raw_in_other_python(ctx)
    out = []
    for x in raw_data or []:
        d, name = x['device'], x.get('name'); kind = d.split('.')[0].lower()
        slot = _slot(x.get('pci'))
        cap = [str(c).lower() for c in x.get('capabilities') or []]
        out.append({'type': kind if kind in ('cpu', 'gpu', 'npu') else 'unknown', 'name': re.sub(r'\s*\((i|d)GPU\)\s*$', '', name) if name else None,
                    'precisions': [p for p in PRECISIONS if p in cap], 'shared_memory': 'INTEGRATED' in str(x.get('device_type')).upper(),
                    **({'pci_slot': slot} if slot else {}), 'backend': {'name': 'openvino', 'device': d}})
    return out or None


# ---------------- the AI capability (declared by the OpenVINO catalog; measured by it) ----------------
def device_gops(core):
    """[{'device', 'gops'}] for each device of `core` (openvino.Core): DEVICE_GOPS by type ('f16', 'i8'…), or None if the
    device does not report it. It is the only reading: it runs here, in the Python that has OpenVINO, and becomes the script of the other Python"""
    out = []
    for d in core.available_devices:
        try: g = core.get_property(d, 'DEVICE_GOPS'); g = {(k.get_type_name() if hasattr(k, 'get_type_name') else str(k)): float(v) for k, v in g.items()}
        except Exception: g = None
        out.append({'device': d, 'gops': g})
    return out


# the script of the other Python: the code of the function above, with no hand-written copy, and the output as JSON (the last line)
GOPS_QUERY = 'import json, openvino\n' + inspect.getsource(device_gops) + '\nprint(json.dumps(device_gops(openvino.Core())))\n'
MEASURE_TIME_S = 900


def capability_of(raw_data):
    """the TOPS from DEVICE_GOPS (giga-operations per second, by type); zeros (a device it does not measure) are left out"""
    from hw_ai_probe.ai import TOPS_DECIMALS
    out = []
    for x in raw_data or []:
        g = x.get('gops') or {}
        i8 = max(g.get('i8') or 0, g.get('u8') or 0); f16 = g.get('f16') or 0
        if not i8 and not f16: continue
        out.append({'backend': NAME, 'device': x['device'], 'declared_int8_tops': round(i8 / 1000, TOPS_DECIMALS) if i8 else None,
                    'declared_fp16_tops': round(f16 / 1000, TOPS_DECIMALS) if f16 else None, 'declared_memory_bandwidth_gb_s': None,
                    'declared_source': 'OpenVINO DEVICE_GOPS'})
    return out


def capability(ctx):
    mod = ctx.import_module('openvino') if ctx else None
    if mod is not None:
        raw_data = device_gops(mod.Core())
    else: raw_data = ctx.in_other_python(NAME, 'openvino', GOPS_QUERY, OTHER_PYTHON_TIMEOUT_S) if ctx else None
    return capability_of(raw_data if isinstance(raw_data, list) else [])


def _python(ctx):
    """the Python that has OpenVINO: this one, the configured one or one found by the search; None without it"""
    return sys.executable if ctx.import_module(MODULE) is not None else ctx.python_for(NAME, MODULE)


def job_command(ctx, target, job, args):
    """the command that runs one of the JOBS on this OpenVINO device, or None without a Python that has OpenVINO"""
    py = _python(ctx)
    return [py, '-I', os.path.join(os.path.dirname(__file__), JOBS[job]), str(target), *args] if py else None


def measure(ctx, target, seconds):
    """measures the OpenVINO device in the Python that has it (_measure_openvino.py); without it, None"""
    py = _python(ctx)
    if not py: return None
    script = os.path.join(os.path.dirname(__file__), '_measure_openvino.py')
    from hw_ai_probe import ai
    sizes, no_room = ai.host_bandwidth_sizes(ctx, target)                    # the bandwidth sizes that fit in the free RAM (ADR-0014)
    if no_room: return no_room
    output = ctx.run_cmd([py, '-I', script, str(target), str(seconds), ','.join(str(t) for t in sizes), str(ai.measure_limit_s(MEASURE_TIME_S))],
                         MEASURE_TIME_S)   # -I: no plugins folder on the path
    try: return json.loads((output or '').strip().splitlines()[-1])
    except (ValueError, IndexError): return {'problem': f'the OpenVINO measurement on {target} gave no answer (timeout or crash)',
                                             'hint': 'run it again; if it repeats, update the device driver and OpenVINO'}
