"""A GPU agora. Leitura pura, sem cache nem arquivo:
quem compartilha a leitura entre processos (e acusa intrusos) é o programa que usa a lib.
  ler_agora() → {'processes': [{'pid', 'memory_used_mb' (None quando o driver não mede por processo), 'name'}], 'memory_used_mb', 'memory_mb',
  'utilization_pct'}
Cada plugin de backend do inventário que sabe ler o uso tem uso(); vale o primeiro que responde. Sem nenhum, a GPU vazia."""
from hw_ai_probe.inventario import backends

VAZIA = {'processes': [], 'memory_used_mb': 0, 'memory_mb': 0, 'utilization_pct': 0}


def ler_dispositivos():
    """o uso de cada placa pelos plugins que sabem ler (uso_dispositivos): [{'backend', 'index', 'name', 'utilization_pct',
    'memory_used_mb', 'memory_mb', 'temperature_c', 'clock_mhz'}] — o get usage casa com o id do inventário pelo backend e o índice"""
    out = []
    for _, mod in backends.descobrir():
        if not hasattr(mod, 'uso_dispositivos'): continue
        try: out.extend(mod.uso_dispositivos() or [])
        except Exception: continue                                  # noqa: BLE001 — plugin que quebra não derruba a leitura
    return out


def ler_agora():
    for _, mod in backends.descobrir():
        if not hasattr(mod, 'uso'): continue
        try: v = mod.uso()
        except Exception: continue                                  # noqa: BLE001 — plugin que quebra não derruba a leitura
        if v and (v.get('memory_mb') or v.get('processes')): return v
    return dict(VAZIA, processes=[])
