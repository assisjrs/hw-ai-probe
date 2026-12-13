"""Vulkan: `vulkaninfo --summary`, se existir. GPUs de software (tipo CPU, como llvmpipe) não contam."""
import re

NOME = 'vulkan'


def _hex4(v):
    return re.sub(r'^0x', '', v.strip().lower()).zfill(4)


def detectar(ctx):
    exe = ctx.achar('vulkaninfo')
    if not exe: return None
    saida = ctx.roda([exe, '--summary'], 30)
    if not saida: return None
    out = []
    for m in re.finditer(r'^GPU(\d+):\s*\n((?:[ \t]+.*\n?)+)', saida, re.M):
        campos = {k: v.strip() for k, v in re.findall(r'^\s*(\w+)\s*=\s*(.*)$', m.group(2), re.M)}
        tipo = campos.get('deviceType', '')
        if not campos.get('deviceName') or 'DEVICE_TYPE_CPU' in tipo: continue
        out.append({'type': 'gpu', 'name': campos['deviceName'], 'driver_version': campos.get('driverVersion'),
                    'model': f"pci:{_hex4(campos['vendorID'])}:{_hex4(campos['deviceID'])}" if 'vendorID' in campos and 'deviceID' in campos else None,
                    'shared_memory': 'INTEGRATED' in tipo, 'backend': {'name': 'vulkan', 'index': int(m.group(1))}})
    return out or None
