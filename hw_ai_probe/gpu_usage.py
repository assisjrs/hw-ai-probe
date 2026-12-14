"""The GPU right now. A pure read, with no cache and no file:
the program that uses the library shares the reading between processes (and flags intruders).
  read_now() → {'processes': [{'pid', 'memory_used_mb' (None when the driver does not measure per process), 'name'}], 'memory_used_mb',
  'memory_mb', 'utilization_pct'}
Each inventory backend plugin that knows how to read usage has usage_data(); the first one that answers wins. With none, an empty GPU."""
from hw_ai_probe.inventory import backends

EMPTY_ROW = {'processes': [], 'memory_used_mb': 0, 'memory_mb': 0, 'utilization_pct': 0}


def read_devices(only=None):
    """the usage of each card, from the plugins that can read it (device_usage): [{'backend', 'index', 'name', 'utilization_pct',
    'memory_used_mb', 'memory_mb', 'temperature_c', 'clock_mhz'}] — get usage matches the inventory id by backend and index;
    only(backend) → False skips that plugin (e.g. all its cards are asleep and reading would wake them)"""
    out = []
    for name, mod in backends.discover():
        if not hasattr(mod, 'device_usage') or (only and not only(name)): continue
        try: out.extend(mod.device_usage() or [])
        except Exception: continue                                  # noqa: BLE001 — a plugin that breaks does not break the reading
    return out


def read_now():
    for _, mod in backends.discover():
        if not hasattr(mod, 'usage_data'): continue
        try: v = mod.usage_data()
        except Exception: continue                                  # noqa: BLE001 — a plugin that breaks does not break the reading
        if v and (v.get('memory_mb') or v.get('processes')): return v
    return dict(EMPTY_ROW, processes=[])
