"""The measurements in their own file: measurements.json, in English, per task and per generic
device (cpu.0, gpu.0, npu.0…). Only what was MEASURED; what is decided (preferences, locks, limits) stays with
whoever decides (the program that uses the library).
No state: the caller says the file.
  {"schema": "hw-ai-probe/measurements/v2", "updated_at": "2026-12-10T16:00:00Z",
   "tasks": {"task_a": {"gpu.0": {"value": 47.4, "unit": "x realtime", "quality": "...", "checked": true, "measured_at": "...", "source": "..."}}}}
checked: true = the result matched the reference; false = it ran with a wrong result or did not run; null = no automatic check yet."""
import json, os, time

from hw_ai_probe.contract import TIME_FORMAT

SCHEMA_ID = 'hw-ai-probe/measurements/v2'      # v2 (updated_at, measured_at: a point in time ends with _at)
FIELDS = ('value', 'unit', 'quality', 'checked', 'measured_at', 'source')
TYPE_ORDER = ('cpu', 'gpu', 'npu')



def now(t=None):
    """the date of now (or of the instant t, in seconds since 1970) in the library format (UTC, YYYY-mm-ddTHH:MM:SSZ)"""
    return time.strftime(TIME_FORMAT, time.gmtime(time.time() if t is None else t))


_date_now = now              # write() has a parameter called now (the date given by the caller)


def from_local(text, tz_offset_s=None):
    """'YYYY-mm-dd HH:MM' in local time (the old measurements format) → the library format. tz_offset_s: the offset of local time
    to UTC in seconds (e.g. -3 h = -10800); without it, the time zone of this machine on that date"""
    import calendar
    for input_format in ('%Y-%m-%d %H:%M', '%Y-%m-%d'):           # a date-only value means local midnight
        try: t = time.strptime(text, input_format); break
        except (TypeError, ValueError): continue
    else: return text                                       # an unknown format stays as it is (it does not abort the migration)
    return now(calendar.timegm(t) - tz_offset_s if tz_offset_s is not None else time.mktime(t))


def load(path):
    try:
        with open(path, encoding='utf-8') as f: d = json.load(f)
    except (OSError, ValueError): d = {}
    return {'schema': SCHEMA_ID, 'updated_at': d.get('updated_at'), 'tasks': dict(d.get('tasks', {}))}


def _order(device):
    kind, _, num = device.partition('.')
    return (TYPE_ORDER.index(kind) if kind in TYPE_ORDER else len(TYPE_ORDER), kind, int(num) if num.isdigit() else 0)


def register(data, task, device, measure):
    """puts (or replaces) the measurement of a task on a device; a field outside the schema is an error (no stray non-English keys)"""
    leftover = set(measure) - set(FIELDS)
    if leftover: raise ValueError(f'unknown measurement fields: {", ".join(sorted(leftover))} (allowed: {", ".join(FIELDS)})')
    t = dict(data['tasks'].get(task, {})); t[device] = {k: measure[k] for k in FIELDS if k in measure}
    data['tasks'][task] = dict(sorted(t.items(), key=lambda x: _order(x[0])))
    return data


def write(path, data, now=None):
    data = {'schema': SCHEMA_ID, 'updated_at': now or _date_now(), 'tasks': data['tasks']}
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True); tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8', newline='\n') as f: json.dump(data, f, ensure_ascii=False, indent=1); f.write('\n')
    os.replace(tmp, path)
    return data
