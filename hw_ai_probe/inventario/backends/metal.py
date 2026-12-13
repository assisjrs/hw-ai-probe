"""Metal: só no macOS; usa o system_profiler (o coletor do macOS usa a mesma consulta)."""
from hw_ai_probe.inventario.macos import gpus_do_profiler

NOME = 'metal'


def detectar(ctx):
    if ctx.sistema != 'Darwin' or not ctx.achar('system_profiler'): return None
    out = [{'type': 'gpu', 'name': g['name'], 'vendor': g['vendor'], 'memory_mb': g['memory_mb'], 'shared_memory': g['shared'], 'backend': {'name': 'metal'}}
           for g in gpus_do_profiler(ctx) if g['metal']]
    return out or None
