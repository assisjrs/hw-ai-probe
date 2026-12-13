"""macOS, básico: sysctl (CPU, memória, instruções) e system_profiler (GPU). Sem discos nem áudio por enquanto.
Memória do Apple silicon é unificada: a GPU entra com shared_memory verdadeiro e a memória total da máquina."""
import json, re

from hw_ai_probe.inventory import instructions
from hw_ai_probe.inventory.common import cpu_basica, dispositivo

MB = 1048576
OPCIONAIS = {'avx1_0': 'avx', 'avx2_0': 'avx2', 'sse4_2': 'sse4_2', 'neon': 'neon', 'armv8_2_dotprod': 'dotprod', 'amx_version': 'amx'}


def _sysctl(ctx, chave):
    s = ctx.roda(['sysctl', '-n', chave]); return s.strip() if s else None


def _instrucoes(ctx):
    saida = ctx.roda(['sysctl', 'hw.optional']) or ''
    achados = [OPCIONAIS[m.group(1)] for m in re.finditer(r'^hw\.optional\.(\w+):\s*([1-9]\d*)', saida, re.M) if m.group(1) in OPCIONAIS]
    return list(dict.fromkeys(achados))


def gpus_do_profiler(ctx):
    """[{name, vendor, memory_mb, shared, metal}] do system_profiler SPDisplaysDataType"""
    try: itens = json.loads(ctx.roda(['system_profiler', 'SPDisplaysDataType', '-json']) or '{}').get('SPDisplaysDataType') or []
    except ValueError: return []
    out = []
    for i in itens:
        mem = re.match(r'(\d+)\s*(GB|MB)', str(i.get('spdisplays_vram') or i.get('spdisplays_vram_shared') or ''), re.I)
        mb = int(mem.group(1)) * (1024 if mem.group(2).upper() == 'GB' else 1) if mem else None
        out.append({'name': i.get('sppci_model') or i.get('_name'), 'vendor': re.sub(r'^sppci_vendor_', '', str(i.get('spdisplays_vendor') or '')) or None,
                    'memory_mb': mb, 'shared': 'spdisplays_vram_shared' in i, 'metal': any('metal' in f.lower() for f in map(str, list(i) + list(i.values())))})
    return out


def coletar(ctx):
    inst = _instrucoes(ctx)
    nome, mem, nucleos = _sysctl(ctx, 'machdep.cpu.brand_string'), _sysctl(ctx, 'hw.memsize'), _sysctl(ctx, 'hw.ncpu')
    cpu = dispositivo('cpu', name=nome, instructions=inst, precisions=instructions.precisoes_cpu(inst), raw={'thread_count': int(nucleos) if nucleos and nucleos.isdigit() else None}) if nome else cpu_basica(ctx)
    total = int(mem) // MB if mem and mem.isdigit() else None
    gpus = [dispositivo('gpu', name=g['name'], vendor=g['vendor'], memory_mb=total if g['shared'] and total else g['memory_mb'], shared_memory=g['shared'])
            for g in gpus_do_profiler(ctx)]
    return {'devices': [cpu] + gpus, 'memory': {'memory_mb': total, 'modules': []}, 'disks': [], 'audio': []}
