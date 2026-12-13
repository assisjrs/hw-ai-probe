"""OpenVINO: lista os dispositivos dele (CPU, GPU.n, NPU) com nome completo, tipo integrado/discreto e precisões. Se o módulo importa
aqui, pergunta direto; se não, e HW_AI_PROBE_PYTHON_OPENVINO aponta outro Python (o OpenVINO num ambiente só dele), pergunta
por ele, num processo à parte. Sem nenhum dos dois, o plugin some."""
import inspect, json, os, re

NOME = 'openvino'
MODULO = 'openvino'
PRECISOES = ('fp32', 'fp16', 'bf16', 'int8', 'int4')
TEMPO_NOUTRO_PYTHON_S = 120

# o que roda no outro Python: a mesma consulta, em JSON (a última linha da saída)
CONSULTA = r'''
import json, openvino
core = openvino.Core(); out = []
def prop(d, n):
    try: return core.get_property(d, n)
    except Exception: return None
for d in core.available_devices:
    out.append({'device': d, 'name': prop(d, 'FULL_DEVICE_NAME'), 'capabilities': [str(c) for c in (prop(d, 'OPTIMIZATION_CAPABILITIES') or [])],
                'device_type': str(prop(d, 'DEVICE_TYPE'))})
print(json.dumps(out))
'''


def _prop(core, dispositivo, nome):
    try: return core.get_property(dispositivo, nome)
    except Exception: return None                                   # noqa: BLE001 — nem todo dispositivo tem toda propriedade


def _cru_aqui(mod):
    try:
        core = mod.Core()
        return [{'device': d, 'name': _prop(core, d, 'FULL_DEVICE_NAME'), 'capabilities': _prop(core, d, 'OPTIMIZATION_CAPABILITIES') or [],
                 'device_type': _prop(core, d, 'DEVICE_TYPE')} for d in core.available_devices]
    except Exception: return None                                   # noqa: BLE001


def _cru_noutro_python(ctx):
    """no Python que tem o OpenVINO (a variável, a configuração da lib ou a busca: comum.Ctx.python_de)"""
    r = ctx.noutro_python(NOME, 'openvino', CONSULTA, TEMPO_NOUTRO_PYTHON_S)
    return r if isinstance(r, list) else None


def dica(d):
    """o que instalar quando o dispositivo Intel não tem backend"""
    if 'intel' not in (d.get('vendor') or '').lower(): return None
    return 'install OpenVINO (pip install openvino) in a Python environment, then: hw-ai-probe set backend-python openvino <that python>'


def detectar(ctx):
    mod = ctx.importar('openvino')
    cru = _cru_aqui(mod) if mod is not None else _cru_noutro_python(ctx)
    out = []
    for x in cru or []:
        d, nome = x['device'], x.get('name'); tipo = d.split('.')[0].lower()
        cap = [str(c).lower() for c in x.get('capabilities') or []]
        out.append({'type': tipo if tipo in ('cpu', 'gpu', 'npu') else 'unknown', 'name': re.sub(r'\s*\((i|d)GPU\)\s*$', '', nome) if nome else None,
                    'precisions': [p for p in PRECISOES if p in cap], 'shared_memory': 'INTEGRATED' in str(x.get('device_type')).upper(),
                    'backend': {'name': 'openvino', 'device': d}})
    return out or None


# ---------------- a capacidade de IA (declarada pelo catálogo do OpenVINO; medida por ele) ----------------
def gops_dos_dispositivos(core):
    """[{'device', 'gops'}] de cada dispositivo do `core` (openvino.Core): o DEVICE_GOPS por tipo ('f16', 'i8'…), ou None se o
    dispositivo não o informa. É a única leitura: roda aqui, no Python que tem o OpenVINO, e vira o script do outro Python"""
    out = []
    for d in core.available_devices:
        try: g = core.get_property(d, 'DEVICE_GOPS'); g = {(k.get_type_name() if hasattr(k, 'get_type_name') else str(k)): float(v) for k, v in g.items()}
        except Exception: g = None
        out.append({'device': d, 'gops': g})
    return out


# o script do outro Python: o código da função acima, sem cópia escrita à mão, e a saída em JSON (a última linha)
CONSULTA_GOPS = 'import json, openvino\n' + inspect.getsource(gops_dos_dispositivos) + '\nprint(json.dumps(gops_dos_dispositivos(openvino.Core())))\n'
TEMPO_MEDIR_S = 900


def capacidade_de(cru):
    """os TOPS do DEVICE_GOPS (giga-operações por segundo, por tipo); os zeros (dispositivo que ele não mede) ficam de fora"""
    out = []
    for x in cru or []:
        g = x.get('gops') or {}
        i8 = max(g.get('i8') or 0, g.get('u8') or 0); f16 = g.get('f16') or 0
        if not i8 and not f16: continue
        out.append({'backend': NOME, 'device': x['device'], 'declared_int8_tops': round(i8 / 1000, 1) if i8 else None,
                    'declared_fp16_tops': round(f16 / 1000, 1) if f16 else None, 'declared_memory_bandwidth_gb_s': None,
                    'declared_source': 'OpenVINO DEVICE_GOPS'})
    return out


def capacidade(ctx):
    mod = ctx.importar('openvino') if ctx else None
    if mod is not None:
        cru = gops_dos_dispositivos(mod.Core())
    else: cru = ctx.noutro_python(NOME, 'openvino', CONSULTA_GOPS, TEMPO_NOUTRO_PYTHON_S) if ctx else None
    return capacidade_de(cru if isinstance(cru, list) else [])


def medir_ia(ctx, alvo, segundos):
    """mede o dispositivo do OpenVINO no Python que o tem (_measure_openvino.py); sem ele, None"""
    import sys
    py = sys.executable if ctx.importar('openvino') is not None else ctx.python_de(NOME, 'openvino')
    if not py: return None
    script = os.path.join(os.path.dirname(__file__), '_measure_openvino.py')
    from hw_ai_probe import ai
    tamanhos = ','.join(str(t) for t in ai.tamanhos_banda(getattr(ctx, 'cache_mb', lambda: None)()))   # os da banda
    saida = ctx.roda([py, '-I', script, str(alvo), str(segundos), tamanhos], TEMPO_MEDIR_S)   # -I: sem a pasta dos plugins no caminho
    try: return json.loads((saida or '').strip().splitlines()[-1])
    except (ValueError, IndexError): return {'problem': f'the OpenVINO measurement on {alvo} gave no answer (timeout or crash)',
                                             'hint': 'run it again; if it repeats, update the device driver and OpenVINO'}
