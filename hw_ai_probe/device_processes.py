"""The programs that use each GPU and NPU now. Stateless and dependency-free.
  read(inventory) -> [{'device', 'pid', 'name', 'utilization_pct', 'memory_used_mb', 'shared_memory_used_mb'}]: a row for each program in each
  chip it has open, also the idle ones; by chip, the busiest first. 0 was measured; None is unknown
Windows: the GPU performance counters of each process, for any vendor and without administrator, with the ids of usage.read() (matched by
LUID, no inventory needed). It takes usage.COUNTERS_WINDOW_S, because a rate needs two samples, or as long as the tool of the card, whichever
is longer: every source is read at the same time. Elsewhere: the processes that the
plugins read (gpu_usage), with their memory and no usage. The processes that compute on a CUDA card, with its index: gpu_usage.read_now()."""
import concurrent.futures, platform, re

from hw_ai_probe import gpu_usage, processes, usage
from hw_ai_probe.console import Error
from hw_ai_probe.inventory import common, dxcore as _dxcore, dxgi as _dxgi

COUNTERS = (r'\GPU Engine(*)\Utilization Percentage', r'\GPU Process Memory(*)\Dedicated Usage', r'\GPU Process Memory(*)\Shared Usage')
MEMORY_FIELDS = {'dedicated usage': 'memory_used_mb', 'shared usage': 'shared_memory_used_mb'}
UNSEEN_LOAD_PCT = 5              # the tool of the card above the counters by more than this: there is a load that they do not see
_PID = re.compile(r'^pid_(\d+)_', re.I)


def by_program(samples):
    """{(luid, pid): {'utilization_pct' (its busiest engine), 'memory_used_mb', 'shared_memory_used_mb'}} from the counter samples;
    None for what has no sample"""
    out = {}
    for s in samples:
        pid, luid = _PID.search(s['i']), usage.LUID.search(s['i'])
        if not pid or not luid: continue
        x = out.setdefault((luid.group(1).lower(), int(pid.group(1))), {'utilization_pct': None, **dict.fromkeys(MEMORY_FIELDS.values())})
        if s['c'] in MEMORY_FIELDS: field = MEMORY_FIELDS[s['c']]; x[field] = (x[field] or 0) + s['v'] / usage.MB        # linked cards add up
        else: x['utilization_pct'] = max(x['utilization_pct'] or 0.0, min(100.0, s['v']))
    return {k: {f: v if v is None else round(v, 1) if f == 'utilization_pct' else round(v) for f, v in x.items()} for k, x in out.items()}


def _unseen(chips, readings):
    """the ids of the chips with a load that the counters do not see, by the tool of the card (ADR-0041)"""
    counted = {c['device']: c['utilization_pct'] or 0 for c in chips}
    return {c['device'] for c in usage._with_card_tool([dict(c) for c in chips], readings)
            if (c['utilization_pct'] or 0) - counted[c['device']] > UNSEEN_LOAD_PCT}


def _listed(read_fn):
    try: return read_fn() or []
    except Exception: return []                                 # noqa: BLE001 — without the adapters the programs still come, in an unknown chip


def _windows(counters, dxgi, dxcore, readings, names):
    sources = (counters, lambda: _listed(dxgi), lambda: _listed(dxcore), readings, names)
    with concurrent.futures.ThreadPoolExecutor(len(sources)) as pool:           # also so that the card and its programs are of the same moment
        samples, adapters, core, cards, names = (f.result() for f in [pool.submit(s) for s in sources])
    if not samples:
        raise Error('the performance counters gave no data: the programs that use each chip are unknown',
                    'run outside a sandbox, or check that the Performance Counters service is enabled (lodctr /r as administrator)')
    adapt = usage.adapters(samples); ids = usage.device_ids(adapt, adapters, core); software = usage._by_luid(a for a in adapters if a.get('software'))
    unseen = _unseen(usage.devices(adapt, adapters, core), cards); out = []
    for (luid, pid), x in by_program(samples).items():
        if luid in software: continue
        device = ids.get(luid)
        out.append({'device': device, 'pid': pid, 'name': names.get(pid), **x})
        if device in unseen: out[-1]['utilization_pct'] = None
    return out


def _by_plugins(inventory, readings, warn):
    read = {(r['backend'], r['index']) for r in readings()}
    chips = [d for d in inventory.get('devices') or [] if d['type'] in ('gpu', 'npu')]
    missing = [d['id'] for d in chips if not any((b['name'], b.get('index')) in read for b in d.get('backends') or [])]
    hint = 'on Windows every GPU and NPU is read; elsewhere, only the cards whose own tool lists its processes, when it is installed'
    if len(missing) == len(chips): raise Error('the programs that use each chip cannot be read on this machine', hint)
    if missing and warn: warn({'source': 'device-processes', 'problem': f'the programs that use {", ".join(missing)} are unknown', 'hint': hint})
    return [{'device': p['device'], 'pid': p['pid'], 'name': p['name'], 'utilization_pct': None, 'memory_used_mb': p['memory_used_mb'],
             'shared_memory_used_mb': None} for p in gpu_usage.read_now(inventory)['processes']]


def _names(): return {p['pid']: p['name'] for p in processes.read()}


def _order(row):
    kind, _, number = (row['device'] or '~').partition('.')     # an unknown chip comes last
    return kind, int(number or 0), -(row['utilization_pct'] or 0), -(row['memory_used_mb'] or 0) - (row['shared_memory_used_mb'] or 0)


def read(inventory=None, system=None, counters=None, dxgi=None, dxcore=None, readings=None, names=None, warn=None):
    """the rows of the module docstring. An empty list says that no program uses the chips; when nothing can be read, an Error with a hint.
    inventory: the one already collected, used only off Windows (without it, it is collected once per process); warn(warning) hears of the
    chips that could not be read; the other arguments replace each source of data"""
    readings = readings or gpu_usage.read_devices
    if (system or platform.system()) == 'Windows':
        rows = _windows(counters or (lambda: usage.pdh_counters(COUNTERS)), dxgi or _dxgi.list_all, dxcore or _dxcore.list_all, readings, names or _names)
    else: rows = _by_plugins(inventory if inventory is not None else usage._process_inventory(), readings, warn)
    return common.sanitize(sorted(rows, key=_order))
