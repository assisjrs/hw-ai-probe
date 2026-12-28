"""ROCm: `rocm-smi --showproductname --showbus --showmeminfo vram --json`, if it exists."""
import json, re

NAME = 'rocm'
MB = 1048576
PCI_VENDOR = '1002'


def _is_amd(d):
    if d.get('vendor'): return bool(re.search(r'\b(amd|advanced micro)', d['vendor'], re.I))
    model = (d.get('model') or '').lower()
    return model.startswith(f'pci:{PCI_VENDOR}:') or bool(re.search(r'\b(amd|radeon)\b', d.get('name') or '', re.I))


def hint(d):
    return 'install ROCm (it brings rocm-smi)' if d['type'] == 'gpu' and _is_amd(d) else None


def detect(ctx):
    exe = ctx.find('rocm-smi')
    if not exe: return None
    try: data = json.loads(ctx.run_cmd([exe, '--showproductname', '--showbus', '--showmeminfo', 'vram', '--json'], 30) or '')
    except ValueError: return None
    if not isinstance(data, dict): return None
    out = []
    for key, d in data.items():
        m = re.fullmatch(r'card(\d+)', key)
        if not m or not isinstance(d, dict): continue
        name = next((v for k, v in d.items() if re.search(r'series|product name|card model', k, re.I)), None)
        mem = next((v for k, v in d.items() if 'vram total memory' in k.lower()), None)
        slot = str(d.get('PCI Bus') or '').lower()                    # '0000:0A:00.0': the address as Linux writes it, in capital letters
        out.append({'type': 'gpu', 'name': name, 'vendor': 'AMD', **({'pci_slot': slot} if slot else {}), 'memory_mb': round(int(mem) / MB) if str(mem).isdigit() else None,
                    'backend': {'name': 'rocm', 'index': int(m.group(1))}})
    return out or None
