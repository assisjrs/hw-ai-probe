"""Vulkan: `vulkaninfo --summary`, if present. Software GPUs (CPU type, like llvmpipe) do not count."""
import re

NAME = 'vulkan'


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
