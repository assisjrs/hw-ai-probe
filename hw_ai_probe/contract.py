"""the output contract (contract.json, next to this file): each field, its type and whether it may be null or missing. The tests validate
the real and the fake outputs against it, and pin the fingerprint of each version: changing a field forces a version bump and migrating the files."""
import datetime, functools, json, math, os, re

FILE_PATH = os.path.join(os.path.dirname(__file__), 'contract.json')
NAME = re.compile(r'^[a-z][a-z0-9]*(_[a-z0-9]+)*$')
BASIC_TYPES = {'str': (str,), 'bool': (bool,), 'count': (int,), 'int': (int,), 'num': (int, float), 'time': (str,), 'raw': (dict,)}
TIME_FORMAT = '%Y-%m-%dT%H:%M:%SZ'                                             # how every date is written: ISO 8601 in UTC, with seconds and Z
TIME_PATTERN = re.compile(r'^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(:\d{2})?Z$')       # what is accepted when read: the measurements written before the seconds have none
MEASURES = ('int', 'num')


@functools.lru_cache(maxsize=1)
def load():
    with open(FILE_PATH, encoding='utf-8') as f: return json.load(f)


def _leaf(spec):
    """'num?*' → ('num', may be null, may be missing)"""
    return spec.rstrip('?*'), '?' in spec, '*' in spec


def _resolve(spec, c):
    return c['types'].get(spec, spec) if isinstance(spec, str) and spec in c['types'] else spec


def _errors(value, spec, where, c):
    spec = _resolve(spec, c)
    if isinstance(spec, list):
        if not isinstance(value, list): return [f'{where}: expected a list']
        return [e for i, v in enumerate(value) for e in _errors(v, spec[0], f'{where}[{i}]', c)]
    if isinstance(spec, dict):
        if not isinstance(value, dict): return [f'{where}: expected an object']
        out = [f'{where}.{k}: unknown field (not in the contract)' for k in value if k not in spec]
        for k, s in spec.items():
            if k not in value:
                if not (isinstance(s, str) and _leaf(s)[2]): out.append(f'{where}.{k}: missing field')
                continue
            out += _errors(value[k], s.rstrip('*') if isinstance(s, str) else s, f'{where}.{k}', c)
        return out
    kind, null, _ = _leaf(spec)
    if value is None: return [] if null else [f'{where}: null where the contract does not allow it']
    if kind in c['types']: return _errors(value, kind, where, c)
    if not isinstance(value, BASIC_TYPES[kind]) or (isinstance(value, bool) and kind != 'bool'):
        return [f'{where}: expected {kind}, got {type(value).__name__}']
    if kind in MEASURES and not math.isfinite(value): return [f'{where}: not a finite number ({value})']
    if kind == 'count' and value < 0: return [f'{where}: a count cannot be negative ({value})']
    if kind == 'time' and not _valid_time(value): return [f'{where}: expected an ISO 8601 UTC time ending in Z, got {value!r}']
    if kind == 'raw': return [f'{where}.{k}: breaks the naming rule (English snake_case)' for k in value if not NAME.match(str(k))]
    return []


def _valid_time(text):
    if not TIME_PATTERN.match(text): return False
    try: datetime.datetime.fromisoformat(text.replace('Z', '+00:00')); return True
    except ValueError: return False                                         # 9999-99-99T99:99Z: the right shape, an impossible date


def validate(value, output):
    """the errors (empty list = compliant) of an output ('inventory', 'get usage'…) or of a type ('device') against the contract"""
    c = load()
    spec = c['outputs'].get(output, output if output in c['types'] else None)
    if spec is None: raise KeyError(f'no output or type named {output!r} in the contract')
    return _errors(value, spec, output, c)


def fields(output):
    """the field names of an output (at every level), to check the explain texts"""
    c = load(); out = set()
    def walk(s):
        s = _resolve(s, c)
        if isinstance(s, list): walk(s[0])
        elif isinstance(s, dict):
            for k, v in s.items(): out.add(k); walk(v)
        elif isinstance(s, str) and _leaf(s)[0] in c['types']: walk(_leaf(s)[0])
    walk(c['outputs'][output]); return out


def naming_errors(c=None):
    """the naming rule in the contract itself: English snake_case; int and num are measures and end with their unit"""
    c = c or load(); out = []
    def walk(s, where):
        if isinstance(s, list): return walk(s[0], where)
        if not isinstance(s, dict): return
        for k, v in s.items():
            if not NAME.match(k): out.append(f'{where}.{k}: breaks the naming rule (English snake_case)')
            leaf = _leaf(v)[0] if isinstance(v, str) else None
            if leaf in MEASURES and not any(k.endswith(u) for u in c['units']) and not (k == 'value' and 'unit' in s):   # value + unit: the unit varies
                out.append(f'{where}.{k}: a measure must end with its unit ({", ".join(c["units"])}) or be a count')
            if (leaf == 'time') != k.endswith('_at'): out.append(f'{where}.{k}: a point in time ends with _at, and only it')
            walk(v, f'{where}.{k}')
    for name, s in {**c.get('types', {}), **c['outputs']}.items(): walk(s, name)
    return out
