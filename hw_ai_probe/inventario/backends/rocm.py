"""ROCm: `rocm-smi --showproductname --showmeminfo vram --json`, se existir."""
import json, re

NOME = 'rocm'
MB = 1048576


def dica(d):
    return 'install ROCm (it brings rocm-smi)' if d['type'] == 'gpu' and re.search(r'\b(amd|advanced micro)', d.get('vendor') or '', re.I) else None


def detectar(ctx):
    exe = ctx.achar('rocm-smi')
    if not exe: return None
    try: dados = json.loads(ctx.roda([exe, '--showproductname', '--showmeminfo', 'vram', '--json'], 30) or '')
    except ValueError: return None
    if not isinstance(dados, dict): return None
    out = []
    for chave, d in dados.items():
        m = re.fullmatch(r'card(\d+)', chave)
        if not m or not isinstance(d, dict): continue
        nome = next((v for k, v in d.items() if re.search(r'series|product name|card model', k, re.I)), None)
        mem = next((v for k, v in d.items() if 'vram total memory' in k.lower()), None)
        out.append({'type': 'gpu', 'name': nome, 'vendor': 'AMD', 'memory_mb': round(int(mem) / MB) if str(mem).isdigit() else None,
                    'backend': {'name': 'rocm', 'index': int(m.group(1))}})
    return out or None
