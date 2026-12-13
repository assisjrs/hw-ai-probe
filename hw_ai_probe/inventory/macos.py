"""macOS, basic: sysctl (CPU, memory, instructions) and system_profiler (GPU). No disks or audio for now.
Apple silicon memory is unified: the GPU enters with shared_memory true and the total memory of the machine."""
import json, re

from hw_ai_probe.inventory import instructions
from hw_ai_probe.inventory.common import basic_cpu, new_device

MB = 1048576
OPTIONAL_FIELDS = {'avx1_0': 'avx', 'avx2_0': 'avx2', 'sse4_2': 'sse4_2', 'neon': 'neon', 'armv8_2_dotprod': 'dotprod', 'amx_version': 'amx'}


def _sysctl(ctx, key):
    s = ctx.run_cmd(['sysctl', '-n', key]); return s.strip() if s else None


def _instructions(ctx):
    output = ctx.run_cmd(['sysctl', 'hw.optional']) or ''
    findings = [OPTIONAL_FIELDS[m.group(1)] for m in re.finditer(r'^hw\.optional\.(\w+):\s*([1-9]\d*)', output, re.M) if m.group(1) in OPTIONAL_FIELDS]
    return list(dict.fromkeys(findings))


def profiler_gpus(ctx):
    """[{name, vendor, memory_mb, shared, metal}] from system_profiler SPDisplaysDataType"""
    try: entries = json.loads(ctx.run_cmd(['system_profiler', 'SPDisplaysDataType', '-json']) or '{}').get('SPDisplaysDataType') or []
    except ValueError: return []
    out = []
    for i in entries:
        mem = re.match(r'(\d+)\s*(GB|MB)', str(i.get('spdisplays_vram') or i.get('spdisplays_vram_shared') or ''), re.I)
        mb = int(mem.group(1)) * (1024 if mem.group(2).upper() == 'GB' else 1) if mem else None
        out.append({'name': i.get('sppci_model') or i.get('_name'), 'vendor': re.sub(r'^sppci_vendor_', '', str(i.get('spdisplays_vendor') or '')) or None,
                    'memory_mb': mb, 'shared': 'spdisplays_vram_shared' in i, 'metal': any('metal' in f.lower() for f in map(str, list(i) + list(i.values())))})
    return out


def collect(ctx):
    instruction_set = _instructions(ctx)
    name, mem, cores = _sysctl(ctx, 'machdep.cpu.brand_string'), _sysctl(ctx, 'hw.memsize'), _sysctl(ctx, 'hw.ncpu')
    cpu = new_device('cpu', name=name, instructions=instruction_set, precisions=instructions.cpu_precisions(instruction_set), raw={'thread_count': int(cores) if cores and cores.isdigit() else None}) if name else basic_cpu(ctx)
    total = int(mem) // MB if mem and mem.isdigit() else None
    gpus = [new_device('gpu', name=g['name'], vendor=g['vendor'], memory_mb=total if g['shared'] and total else g['memory_mb'], shared_memory=g['shared'])
            for g in profiler_gpus(ctx)]
    return {'devices': [cpu] + gpus, 'memory': {'memory_mb': total, 'modules': []}, 'disks': [], 'audio': []}
