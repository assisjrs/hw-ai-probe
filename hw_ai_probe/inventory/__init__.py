"""Inventário de hardware agnóstico de marca: levantar() devolve um dicionário JSON-ável, esquema hw-ai-probe/inventory/v3.

  {"schema", "os": {system, release, machine}, "devices": [{id, type cpu|gpu|npu|unknown, identified, vendor, name, model, driver_version,
   firmware_version, memory_mb, shared_memory, instructions, precisions, backends, hint, raw}], "memory": {memory_mb, modules}, "disks", "audio",
   "warnings": [{source, problem, hint}]}  (as fontes que falharam; vazia quando o retrato está completo)
identified: o sistema disse o que o dispositivo é; backends: como rodar IA nele (pode ser vazia); hint: o que instalar quando não há.

O sistema diz o que existe (PowerShell/CIM, /proc e /sys, sysctl); os plugins de backend (cuda, openvino, directml, vulkan, rocm, metal,
descobertos na hora) acrescentam como usar cada dispositivo. Dispositivo desconhecido não some: entra com identified=false e os dados brutos.
Sem estado e sem rede; a saída não traz usuário nem nome do computador (a pasta do usuário vira ~)."""
import concurrent.futures

from hw_ai_probe import contract
from hw_ai_probe.inventory import backends, common, linux, macos, windows

SCHEMA = contract.carregar()['inventory_schema']     # o contrato é a fonte do esquema (v3: o raw no padrão de nomes)
COLETORES = {'Windows': windows, 'Linux': linux, 'Darwin': macos}


def _checar(ctx, devs, memoria):
    """as checagens que valem em qualquer sistema — o retrato incompleto avisa (a CPU não identificada, a memória sem tamanho)"""
    if any(d['type'] == 'cpu' and not d['identified'] for d in devs):
        ctx.avisar('cpu', 'the system did not identify the CPU (basic data only)', 'run outside a sandbox or check the system query permissions')
    if not memoria.get('memory_mb'):
        ctx.avisar('memory', 'the system did not report the memory size', 'run outside a sandbox or check the system query permissions')


def levantar(ctx=None):
    ctx = ctx or common.Ctx()
    coletor = COLETORES.get(ctx.sistema)
    # o coletor e os plugins esperam programas de fora (PowerShell, as ferramentas dos plugins, outro Python): rodam juntos
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        plugins = ex.submit(backends.rodar_todos, ctx)
        base = coletor.coletar(ctx) if coletor else {'devices': [common.cpu_basica(ctx)], 'memory': {'memory_mb': None, 'modules': []}, 'disks': [], 'audio': []}
        achados = plugins.result()
    devs = base['devices']
    common.integrar(devs, achados)
    common.dar_dicas(devs, backends.descobrir())
    common.atribuir_ids(devs)
    if not base['memory'].get('memory_mb'):                  # sem o sistema, a leitura direta (GlobalMemoryStatusEx, /proc/meminfo)
        try: base['memory']['memory_mb'] = (ctx.memoria() or {}).get('memory_mb')
        except Exception: pass                              # noqa: BLE001 — sem leitura direta, o aviso 'memory' diz
    _checar(ctx, devs, base['memory'])
    inv = {'schema': SCHEMA, 'os': {'system': ctx.sistema, 'release': ctx.release, 'machine': ctx.maquina}, 'devices': devs,
           'memory': base['memory'], 'disks': base['disks'], 'audio': base['audio'], 'warnings': sorted(ctx.avisos, key=lambda a: a['source'])}
    return common.sanitizar(inv, home=ctx.home, usuario=ctx.usuario, host=ctx.host)
