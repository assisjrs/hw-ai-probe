"""As medidas em arquivo próprio: measurements.json, em inglês, por tarefa e por dispositivo
genérico (cpu.0, gpu.0, npu.0…). Só o que foi MEDIDO; o que se decide (preferências, travas, limites) fica com
quem decide (o programa que usa a lib).
Sem estado: quem chama diz o arquivo.
  {"schema": "hw-ai-probe/measurements/v2", "updated_at": "2026-12-10T16:00Z",
   "tasks": {"task-a": {"gpu.0": {"value": 47.4, "unit": "x realtime", "quality": "...", "checked": true, "measured_at": "...", "source": "..."}}}}
checked: true = o resultado conferiu com a referência; false = rodou com resultado errado ou não rodou; null = ainda sem conferência
automática."""
import json, os, time

ESQUEMA = 'hw-ai-probe/measurements/v2'      # v2 (updated_at, measured_at: a hora termina em _at)
CAMPOS = ('value', 'unit', 'quality', 'checked', 'measured_at', 'source')
ORDEM_DOS_TIPOS = ('cpu', 'gpu', 'npu')


FORMATO_DATA = '%Y-%m-%dT%H:%MZ'      # toda data em UTC, YYYY-mm-ddTHH:MMZ


def agora(t=None):
    """a data de agora (ou do instante t, em segundos desde 1970) no formato da lib"""
    return time.strftime(FORMATO_DATA, time.gmtime(time.time() if t is None else t))


_data_de_agora = agora              # o gravar tem um parâmetro chamado agora (a data dada por quem chama)


def de_local(texto, fuso_s=None):
    """'YYYY-mm-dd HH:MM' no horário local (o formato antigo das medidas) → o formato da lib. fuso_s: o deslocamento do horário local
    para o UTC em segundos (ex.: -3 h = -10800); sem ele, o fuso desta máquina naquela data"""
    import calendar
    for formato in ('%Y-%m-%d %H:%M', '%Y-%m-%d'):           # a data só do dia vale a meia-noite local
        try: t = time.strptime(texto, formato); break
        except (TypeError, ValueError): continue
    else: return texto                                       # formato que não se conhece fica como está (não aborta a migração)
    return agora(calendar.timegm(t) - fuso_s if fuso_s is not None else time.mktime(t))


def carregar(arq):
    try:
        with open(arq, encoding='utf-8') as f: d = json.load(f)
    except (OSError, ValueError): d = {}
    return {'schema': ESQUEMA, 'updated_at': d.get('updated_at'), 'tasks': dict(d.get('tasks', {}))}


def _ordem(device):
    tipo, _, num = device.partition('.')
    return (ORDEM_DOS_TIPOS.index(tipo) if tipo in ORDEM_DOS_TIPOS else len(ORDEM_DOS_TIPOS), tipo, int(num) if num.isdigit() else 0)


def registrar(dado, tarefa, device, medida):
    """põe (ou troca) a medida de uma tarefa num dispositivo; campo fora do esquema é erro (nada de chave em português perdida)"""
    sobra = set(medida) - set(CAMPOS)
    if sobra: raise ValueError(f'unknown measurement fields: {", ".join(sorted(sobra))} (allowed: {", ".join(CAMPOS)})')
    t = dict(dado['tasks'].get(tarefa, {})); t[device] = {k: medida[k] for k in CAMPOS if k in medida}
    dado['tasks'][tarefa] = dict(sorted(t.items(), key=lambda x: _ordem(x[0])))
    return dado


def gravar(arq, dado, agora=None):
    dado = {'schema': ESQUEMA, 'updated_at': agora or _data_de_agora(), 'tasks': dado['tasks']}
    os.makedirs(os.path.dirname(os.path.abspath(arq)), exist_ok=True); tmp = arq + '.tmp'
    with open(tmp, 'w', encoding='utf-8', newline='\n') as f: json.dump(dado, f, ensure_ascii=False, indent=1); f.write('\n')
    os.replace(tmp, arq)
    return dado
