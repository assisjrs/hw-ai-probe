"""Metal: macOS only; uses system_profiler (the macOS collector uses the same query)."""
from hw_ai_probe.inventory.macos import profiler_gpus

NAME = 'metal'


def detect(ctx):
    if ctx.system != 'Darwin' or not ctx.find('system_profiler'): return None
    out = [{'type': 'gpu', 'name': g['name'], 'vendor': g['vendor'], 'memory_mb': g['memory_mb'], 'shared_memory': g['shared'], 'backend': {'name': 'metal'}}
           for g in profiler_gpus(ctx) if g['metal']]
    return out or None
