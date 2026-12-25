"""Brand-agnostic hardware inventory: collect_inventory() returns a JSON-able dictionary, schema hw-ai-probe/inventory/v3.

  {"schema", "os": {system, release, machine}, "devices": [{id, type cpu|gpu|npu|unknown, identified, vendor, name, model, driver_version,
   firmware_version, memory_mb, shared_memory, instructions, precisions, backends, hint, raw}], "memory": {memory_mb, modules}, "disks", "audio",
   "warnings": [{source, problem, hint}]}  (the sources that failed; empty when the snapshot is complete)
identified: the system said what the device is; backends: how to run AI on it (may be empty); hint: what to install when there is none.

The system says what exists (PowerShell/CIM, /proc and /sys, sysctl); the backend plugins (cuda, openvino, directml, vulkan, rocm, metal,
discovered on the spot) add how to use each device. An unknown device does not vanish: it comes in with identified=false and the raw data.
No state and no network; the output carries neither the user nor the computer name (the user folder becomes ~)."""
import concurrent.futures

from hw_ai_probe import contract
from hw_ai_probe.inventory import backends, common, linux, macos, windows

SCHEMA = contract.load()['inventory_schema']     # the contract is the source of the schema (v3: raw follows the naming rule)
COLLECTORS = {'Windows': windows, 'Linux': linux, 'Android': linux, 'Darwin': macos}   # Android has the /proc and /sys of Linux


def _check(ctx, devs, memory):
    """the checks that hold on any system — an incomplete snapshot warns (unidentified CPU, memory without a size)"""
    if any(d['type'] == 'cpu' and not d['identified'] for d in devs):
        ctx.warn('cpu', 'the system did not identify the CPU (basic data only)', 'run outside a sandbox or check the system query permissions')
    if not memory.get('memory_mb'):
        ctx.warn('memory', 'the system did not report the memory size', 'run outside a sandbox or check the system query permissions')


def collect(ctx=None):
    ctx = ctx or common.Ctx()
    collector = COLLECTORS.get(ctx.system)
    # the collector and the plugins wait on outside programs (PowerShell, the plugins tools, another Python): they run together
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        plugins = ex.submit(backends.run_all, ctx)
        base = collector.collect(ctx) if collector else {'devices': [common.basic_cpu(ctx)], 'memory': {'memory_mb': None, 'modules': []}, 'disks': [], 'audio': []}
        findings = plugins.result()
    devs = base['devices']
    common.integrate(devs, findings)
    common.give_hints(devs, backends.discover())
    common.assign_ids(devs)
    if not base['memory'].get('memory_mb'):                  # without the system query, the direct read (GlobalMemoryStatusEx, /proc/meminfo)
        try: base['memory']['memory_mb'] = (ctx.memory() or {}).get('memory_mb')
        except Exception: pass                              # noqa: BLE001 — without the direct read, the 'memory' warning says so
    _check(ctx, devs, base['memory'])
    inv = {'schema': SCHEMA, 'os': {'system': ctx.system, 'release': ctx.release, 'machine': ctx.machine}, 'devices': devs,
           'memory': base['memory'], 'disks': base['disks'], 'audio': base['audio'], 'warnings': sorted(ctx.warnings, key=lambda a: a['source'])}
    return common.sanitize(inv, home=ctx.home, user=ctx.user, host=ctx.host)
