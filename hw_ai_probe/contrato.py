"""o contrato das saídas (contrato.json, ao lado): cada campo, o tipo e se pode ser null ou faltar. Os testes validam as saídas de
verdade e as falsas contra ele, e pinam a impressão digital de cada versão: mudar um campo obriga a subir a versão e migrar os arquivos."""
import datetime, functools, json, math, os, re

ARQUIVO = os.path.join(os.path.dirname(__file__), 'contrato.json')
NOME = re.compile(r'^[a-z][a-z0-9]*(_[a-z0-9]+)*$')
BASICOS = {'str': (str,), 'bool': (bool,), 'count': (int,), 'int': (int,), 'num': (int, float), 'time': (str,), 'raw': (dict,)}
HORA = re.compile(r'^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(:\d{2})?Z$')       # ISO 8601 em UTC, com Z (os minutos bastam nas medidas)
MEDIDAS = ('int', 'num')


@functools.lru_cache(maxsize=1)
def carregar():
    with open(ARQUIVO, encoding='utf-8') as f: return json.load(f)


def _folha(spec):
    """'num?*' → ('num', pode ser null, pode faltar)"""
    return spec.rstrip('?*'), '?' in spec, '*' in spec


def _resolve(spec, c):
    return c['types'].get(spec, spec) if isinstance(spec, str) and spec in c['types'] else spec


def _erros(valor, spec, caminho, c):
    spec = _resolve(spec, c)
    if isinstance(spec, list):
        if not isinstance(valor, list): return [f'{caminho}: expected a list']
        return [e for i, v in enumerate(valor) for e in _erros(v, spec[0], f'{caminho}[{i}]', c)]
    if isinstance(spec, dict):
        if not isinstance(valor, dict): return [f'{caminho}: expected an object']
        out = [f'{caminho}.{k}: unknown field (not in the contract)' for k in valor if k not in spec]
        for k, s in spec.items():
            if k not in valor:
                if not (isinstance(s, str) and _folha(s)[2]): out.append(f'{caminho}.{k}: missing field')
                continue
            out += _erros(valor[k], s.rstrip('*') if isinstance(s, str) else s, f'{caminho}.{k}', c)
        return out
    tipo, nulo, _ = _folha(spec)
    if valor is None: return [] if nulo else [f'{caminho}: null where the contract does not allow it']
    if tipo in c['types']: return _erros(valor, tipo, caminho, c)
    if not isinstance(valor, BASICOS[tipo]) or (isinstance(valor, bool) and tipo != 'bool'):
        return [f'{caminho}: expected {tipo}, got {type(valor).__name__}']
    if tipo in MEDIDAS and not math.isfinite(valor): return [f'{caminho}: not a finite number ({valor})']
    if tipo == 'count' and valor < 0: return [f'{caminho}: a count cannot be negative ({valor})']
    if tipo == 'time' and not _hora_valida(valor): return [f'{caminho}: expected an ISO 8601 UTC time ending in Z, got {valor!r}']
    if tipo == 'raw': return [f'{caminho}.{k}: breaks the naming rule (English snake_case)' for k in valor if not NOME.match(str(k))]
    return []


def _hora_valida(texto):
    if not HORA.match(texto): return False
    try: datetime.datetime.fromisoformat(texto.replace('Z', '+00:00')); return True
    except ValueError: return False                                         # 9999-99-99T99:99Z: a forma certa, a data impossível


def validar(valor, saida):
    """os erros (lista vazia = de acordo) de uma saída ('inventory', 'get usage'…) ou de um tipo ('device') contra o contrato"""
    c = carregar()
    spec = c['outputs'].get(saida, saida if saida in c['types'] else None)
    if spec is None: raise KeyError(f'no output or type named {saida!r} in the contract')
    return _erros(valor, spec, saida, c)


def campos(saida):
    """os nomes de campo de uma saída (de todos os níveis), para conferir o explain"""
    c = carregar(); out = set()
    def anda(s):
        s = _resolve(s, c)
        if isinstance(s, list): anda(s[0])
        elif isinstance(s, dict):
            for k, v in s.items(): out.add(k); anda(v)
        elif isinstance(s, str) and _folha(s)[0] in c['types']: anda(_folha(s)[0])
    anda(c['outputs'][saida]); return out


def erros_de_nome(c=None):
    """a regra dos nomes no próprio contrato: snake_case em inglês; int e num são medidas e terminam com a unidade"""
    c = c or carregar(); out = []
    def anda(s, onde):
        if isinstance(s, list): return anda(s[0], onde)
        if not isinstance(s, dict): return
        for k, v in s.items():
            if not NOME.match(k): out.append(f'{onde}.{k}: breaks the naming rule (English snake_case)')
            folha = _folha(v)[0] if isinstance(v, str) else None
            if folha in MEDIDAS and not any(k.endswith(u) for u in c['units']) and not (k == 'value' and 'unit' in s):   # value + unit: a unidade varia
                out.append(f'{onde}.{k}: a measure must end with its unit ({", ".join(c["units"])}) or be a count')
            if (folha == 'time') != k.endswith('_at'): out.append(f'{onde}.{k}: a point in time ends with _at, and only it')
            anda(v, f'{onde}.{k}')
    for nome, s in {**c.get('types', {}), **c['outputs']}.items(): anda(s, nome)
    return out
