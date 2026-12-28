"""DirectML: present when ONNX Runtime has the DmlExecutionProvider (here or in the Python the library configuration points to). The
DirectML index (the ONNX Runtime device_id) is the adapter order in DXGI: each GPU gets its own; without DXGI, it applies to all.
It also measures each adapter (_measure_directml.py), in the Python that has ONNX Runtime with DirectML, NumPy and ONNX."""
import json, os

NAME = 'directml'
MODULE = 'onnxruntime'
INDEXED = True                            # it finds a card by its index: without one, it cannot tell which card to run on
MEASURED_TYPES = ('gpu',)                 # run benchmark ai: the DXGI adapters
MEASURE_HINT = ('install ONNX Runtime with DirectML, NumPy and ONNX in a Python environment (pip install onnxruntime-directml numpy onnx), '
                'then: hw-ai-probe set backend-python directml <that python>')
MEASURE_TIME_S = 900                      # a 2013 integrated GPU runs a 4096 matmul in ~6 s; the script times each test for seconds
PROVIDER = 'DmlExecutionProvider'
# ONNX Runtime (its official builds, except the Windows ones that write to the system event log) sends usage data to Microsoft and keeps a device id
# in the user's cache folder, both from the import on: disable_telemetry_events() comes too late for that; this is its opt-out (ADR-0023)
QUIET_ENV = {'ORT_DISABLE_TELEMETRY': '1'}
QUERY = 'import json, onnxruntime; print(json.dumps(onnxruntime.get_available_providers()))'


def _providers(ctx):
    """the ONNX Runtime providers from here; if this one lacks DirectML (the common CPU build), those of another Python that has it"""
    ort = ctx.import_module(MODULE)
    if ort is not None:
        try: here = list(ort.get_available_providers())
        except Exception: here = []                                 # noqa: BLE001
        if PROVIDER in here: return here
    r = ctx.in_other_python(NAME, MODULE, QUERY, accepts=(QUERY, lambda v: isinstance(v, list) and PROVIDER in v))
    return r if isinstance(r, list) else []


def detect(ctx):
    if PROVIDER not in _providers(ctx): return None
    try: adapters = [a for a in (ctx.dxgi() or []) if not a.get('software')]
    except Exception: adapters = []                              # noqa: BLE001
    if not adapters: return [{'type': 'gpu', 'name': None, 'backend': {'name': NAME}, 'all': True}]
    return [{'type': 'gpu', 'name': a['name'], 'pci_slot': a.get('pci_slot'), **({'model': f'pci:{a["vendor_id"]}:{a["device_id"]}'} if a.get('vendor_id') and a.get('device_id') else {}),
             'backend': {'name': NAME, 'index': a['index']}} for a in adapters]


def _luid(ctx, index):
    """the LUID of the adapter with this DXGI index in this process (the inventory's order), or None. The DXGI order is per process
    on a hybrid laptop (each program's GPU preference changes it); the LUID is the same in every process, so the measuring script
    finds its own index from it"""
    try: adapters = getattr(ctx, 'dxgi', lambda: [])() or []
    except Exception: return None                                  # noqa: BLE001
    return next((a.get('luid') for a in adapters if a.get('index') == index), None)


def measure(ctx, target, seconds):
    """measures the adapter `target` (the DirectML index) in the Python that has ONNX Runtime with DirectML; without that Python, or
    without an adapter index (no DXGI: DirectML listed for every GPU), None"""
    if target is None: return None
    py = ctx.python_for(NAME, MODULE, accepts=(QUERY, lambda v: isinstance(v, list) and PROVIDER in v))
    if not py: return None
    from hw_ai_probe import ai
    sizes, no_room = ai.gpu_bandwidth_sizes(ctx, f'adapter {target}')       # built in the host RAM first, above the GPU cache (ADR-0014)
    if no_room: return no_room
    script = os.path.join(os.path.dirname(__file__), '_measure_directml.py')
    output = ctx.run_cmd([py, '-I', script, str(target), str(seconds), ','.join(str(t) for t in sizes), str(ai.measure_limit_s(MEASURE_TIME_S)),
                          _luid(ctx, target) or '-'],
                         MEASURE_TIME_S)   # -I: no plugins folder on the path; the limit lets the script answer in time (ADR-0020)
    try: return json.loads((output or '').strip().splitlines()[-1])
    except (ValueError, IndexError): return {'problem': f'the DirectML measurement on adapter {target} gave no answer (timeout or crash)',
                                             'hint': 'run it again; if it repeats, update the GPU driver and onnxruntime-directml'}
