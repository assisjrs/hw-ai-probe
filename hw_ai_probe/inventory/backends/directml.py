"""DirectML: present when ONNX Runtime has the DmlExecutionProvider (here or in the Python the library configuration points to). The
DirectML index (the ONNX Runtime device_id) is the adapter order in DXGI: each GPU gets its own; without DXGI, it applies to all."""
NAME = 'directml'
MODULE = 'onnxruntime'
PROVIDER = 'DmlExecutionProvider'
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
    return [{'type': 'gpu', 'name': a['name'], **({'model': f'pci:{a["vendor_id"]}:{a["device_id"]}'} if a.get('vendor_id') and a.get('device_id') else {}),
             'backend': {'name': NAME, 'index': a['index']}} for a in adapters]
