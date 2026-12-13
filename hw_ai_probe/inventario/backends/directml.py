"""DirectML: presente quando o ONNX Runtime tem o DmlExecutionProvider (aqui ou no Python que a configuração da lib aponta). O índice do
DirectML (o device_id do ONNX Runtime) é a ordem dos adaptadores no DXGI: cada GPU recebe o dela; sem DXGI, vale para todas."""
NOME = 'directml'
MODULO = 'onnxruntime'
PROVEDOR = 'DmlExecutionProvider'
CONSULTA = 'import json, onnxruntime; print(json.dumps(onnxruntime.get_available_providers()))'


def _provedores(ctx):
    """os provedores do ONNX Runtime daqui; se este não tem o DirectML (o build comum de CPU), o de outro Python que tenha"""
    ort = ctx.importar(MODULO)
    if ort is not None:
        try: aqui = list(ort.get_available_providers())
        except Exception: aqui = []                                 # noqa: BLE001
        if PROVEDOR in aqui: return aqui
    r = ctx.noutro_python(NOME, MODULO, CONSULTA, aceita=(CONSULTA, lambda v: isinstance(v, list) and PROVEDOR in v))
    return r if isinstance(r, list) else []


def detectar(ctx):
    if PROVEDOR not in _provedores(ctx): return None
    try: adaptadores = [a for a in (ctx.dxgi() or []) if not a.get('software')]
    except Exception: adaptadores = []                              # noqa: BLE001
    if not adaptadores: return [{'type': 'gpu', 'name': None, 'backend': {'name': NOME}, 'all': True}]
    return [{'type': 'gpu', 'name': a['name'], **({'model': f'pci:{a["vendor_id"]}:{a["device_id"]}'} if a.get('vendor_id') and a.get('device_id') else {}),
             'backend': {'name': NOME, 'index': a['index']}} for a in adaptadores]
