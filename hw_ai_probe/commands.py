"""Comandos do console da lib de hardware: get/describe/scan devices e run benchmark. O inventário vem de uma função
(injetável nos testes); nada é gravado a não ser onde o chamador mandar (--file)."""
import json, os, sys

from hw_ai_probe import benchmarks
from hw_ai_probe.console import Erro
from hw_ai_probe.inventory import common

COLUNAS = ('id', 'type', 'name', 'memory_mb', 'backends')
CAMPOS_DISPOSITIVO = {
    'id': 'type.number; within a type, more dedicated memory first (gpu.0 is the dedicated one)',
    'type': 'cpu, gpu, npu or unknown', 'identified': 'true when the operating system said what the device is (false: raw has what it said)',
    'vendor': 'manufacturer as reported', 'name': 'commercial name', 'model': 'model or hardware id (pci:<vendor>:<device> for PCI)',
    'driver_version': 'driver version', 'firmware_version': 'firmware version, when known', 'memory_mb': 'dedicated memory in MB (null if unknown)',
    'shared_memory': 'true when it uses system memory',
    'max_pcie_generation': 'the highest PCIe generation of its link (4 = PCIe 4.0); null for chips inside the processor (no PCIe link)',
    'max_pcie_lane_count': 'the most PCIe lanes of its link (16 = x16); it decides how fast a model loads and how offload suffers', 'instructions': 'instruction sets (cpu) or architecture tags',
    'precisions': 'numeric precisions it computes in (fp32, fp16, bf16, int8…)',
    'backends': 'ways to run AI on it: [{name, index | device}] (cuda, openvino, directml, vulkan, rocm, metal…); empty: none installed',
    'hint': 'what to install when an accelerator has no backend', 'raw': 'what the system reported, untouched',
    'index': 'inside backends: the number of the device in that runtime (cuda:0 → 0)',
    'device': 'inside backends: the name of the device in that runtime (openvino:GPU.0 → GPU.0)',
    'warnings': 'scan devices: the system sources that failed or came back empty ({source, problem, hint}); get devices prints them to stderr'}
CAMPOS_MEDIDA = {'benchmark': 'memory, disk or ai', 'device': 'what was measured (memory, disk, or a chip id in the ai rows)', 'result': 'the measures (each name ends with its unit)',
                 'elapsed_s': 'seconds the whole run took', 'checked': 'true when the automatic check passed',
                 'power_source': 'ai only: ac (plugged in), battery (the measurements can be 30-60% lower) or null (unknown)',
                 'check': 'what was checked (or why it failed)', 'folder': 'disk only: the folder used (the user folder shown as ~)',
                 'note': 'caveats about the measure',
                 # dentro de result: memória
                 'copy_gb_s': 'memory: copy speed (read + write of a block)', 'read_write_gb_s': 'memory: read and write speed',
                 'block_mb': 'memory: size of the block copied', 'repetition_count': 'memory: how many times the block was copied',
                 'thread_count': 'memory: threads used',
                 # dentro de result: disco
                 'write_mb_s': 'disk: write speed', 'read_mb_s': 'disk: read speed', 'file_mb': 'disk: size of the test file',
                 'read_mode': 'disk: unbuffered (bypassed the system cache: the disk itself) or buffered (the system refused it; see note)',
                 # ai: a referência e a máquina
                 'devices': 'ai: one row per chip (the columns above)', 'compute_tops': 'ai, reference: the TOPS of the reference '
                 'machine that scores 1000', 'best_score': 'ai, machine: the best chip score', 'best_device': 'ai, machine: the chip with '
                 'the best score', 'total_score': 'ai, machine: the sum of the best score of each memory domain (independent jobs in '
                 'parallel, not one model split across chips)', 'total_int8_tops': 'ai, machine: measured int8 TOPS summed over the chips',
                 'total_fp16_tops': 'ai, machine: measured fp16 TOPS summed over the chips', 'declared_total_int8_tops': 'ai, machine: '
                 'declared int8 TOPS summed over the chips', 'declared_total_fp16_tops': 'ai, machine: declared fp16 TOPS summed over the chips'}
BENCHMARKS = ('ai', 'disk', 'memory')
CAMPOS_CAPACIDADE = {
    'device': 'the generic id (cpu.0, gpu.0, npu.0)', 'name': 'commercial name',
    'declared_int8_tops': 'int8 tera-operations per second the chip promises (dense, no sparsity): the runtime catalogue, the driver '
                          'count (compute units × clock × rate per unit) or the CPU estimate (cores × base clock × '
                          'operations per cycle of its instruction sets)',
    'declared_fp16_tops': 'fp16 tera-operations per second the chip promises (a CPU without native fp16 counts its fp32 rate)',
    'declared_memory_bandwidth_gb_s': 'memory bandwidth it promises (a discrete GPU: its memory clock × bus; CPU, integrated GPU and '
                                      'NPU: the system RAM, speed × 8 bytes per listed module)',
    'declared_source': 'where the declared numbers come from', 'memory_mb': 'memory the chip can use for AI (a discrete GPU: its '
                       'own; the CPU: the system RAM; an integrated GPU or NPU: the larger of what it reports and half the system RAM)'}
CAMPOS_IA = {**CAMPOS_CAPACIDADE,
    'backend': 'the AI runtime that measured the chip', 'int8_tops': 'measured int8 tera-operations per second: the best checked test (matrix '
    'multiplication or convolution, each checked against a CPU reference: NumPy or PyTorch on the CPU; null when none checked)',
    'fp16_tops': 'measured fp16 tera-operations per second, the same way (see fp16_runs_as)', 'memory_bandwidth_gb_s': 'measured memory read speed (matrix × vector: what bounds an LLM generating '
    'text)', 'transfer_gb_s': 'measured copy speed from system RAM to the chip (null where the runtime does not expose it)',
    'compile_s': 'seconds to prepare (compile) the first computation on the chip', 'startup_s': 'seconds from the start of the '
    'measuring process to the first checked result (runtime load + device + compile)', 'release_s': 'seconds to release what was '
    'allocated', 'memory_released': 'true when the chip memory went back to its level before the test (null where unknown)',
    'fp16_runs_as': 'the precision the runtime really used for the fp16 tests (fp16, or fp32 on a CPU without native fp16)',
    'int8_runs_as': 'the precision the runtime really used for the best int8 test, read from the compiled model (int8; fp16/fp32 = emulated, '
                    'not counted; null = the runtime does not report it, e.g. an NPU)',
    'runs_as': 'one test: the precision it really ran in, read from the compiled model (null when the runtime does not report it)',
    'precision': 'one test: fp16 or int8',
    'score': 'the chip score: 1000 × cube root of (compute/10 TOPS × bandwidth/100 GB/s × memory axis); the memory axis is memory/8 GB '
             'up to 8 GB and then 1 point each time it doubles (16 GB = 2, 32 GB = 3, 64 GB = 4, 128 GB = 5); compute is the geometric '
             'mean of the checked int8 and fp16; no ceiling (older chips below 1000, newer above); null without measures',
    'checked': 'true when every measured number passed its check', 'check': 'what was checked and the errors found',
    'problem': 'why the chip was not measured', 'hint': 'what to do about it',
    'reference': 'the fixed chip worth 1000 points (changing it is a new contract version)',
    'tests': 'every test of every runtime of every chip: device, backend, test (the shape: square matmul, LLM-prefill matmul, 3×3 '
             'convolution), precision, throughput_tops, error_pct (relative error against the CPU, in %) and checked; a chip keeps its '
             'best checked test per precision, and the fully checked runtime with the best score',
    'throughput_tops': 'tera-operations per second of one test (throughput: many requests at once)',
    'bandwidth_gb_s': 'one bandwidth test (matrix × vector of one size): GB/s read; the chip keeps the best size above twice its cache',
    'latency_ms': 'one request alone, waiting for its result (median), in milliseconds: what real-time voice and the first token of an '
                  'LLM feel; null when the test did not check', 'error_pct': 'relative error of one test against the CPU reference, in % (null when the result was not finite)',
    'test': 'the shape of one test',
    **{f'llm_{b}b_int4_tok_s': f'the ceiling of tokens per second for a {b}-billion-parameter LLM in int4 on this chip: the best checked '
                                f'bandwidth ÷ the weights ({b} × 0.5 byte × 1.1 = {b * 0.55:g} GB); one user at a time, the whole model in '
                                'this chip memory; real programs reach about 60–85% of it; the prompt reading (prefill) is not included; '
                                'null when the model does not fit in the chip memory' for b in (3, 7, 14, 32, 70)}, 'machine': 'best_score and best_device (what one job alone reaches), total_score (the sum of the chips: how much runs in '
               'parallel; integrated GPU, NPU and CPU share the system RAM), total_int8_tops and total_fp16_tops (the measured TOPS of '
               'the chips added up) and declared_total_int8_tops / declared_total_fp16_tops (the same for the declared)'}
COLUNAS_IA = {'devices': ('device', 'name', 'backend', 'int8_tops', 'fp16_tops', 'memory_bandwidth_gb_s', 'memory_mb', 'llm_7b_int4_tok_s',
                          'score', 'checked'),
              'tests': ('device', 'backend', 'test', 'precision', 'runs_as', 'throughput_tops', 'bandwidth_gb_s', 'latency_ms', 'error_pct',
                        'checked')}


def _tamanho(opcoes):
    v = opcoes.get('size_mb')
    if v is None: return None
    if v is True or not str(v).isdigit() or int(v) < 1:
        raise Erro(f'invalid --size-mb: {v}', 'use a whole number of megabytes, e.g. --size-mb 128')
    return int(v)


def registrar(con, levantar):
    def achar(nomes, inv=None):
        inv = inv or levantar(); devs = inv['devices']
        for w in inv.get('warnings') or []: _avisar(w)    # o retrato incompleto avisa na saída de erro (o JSON não muda)
        if not nomes: return devs
        faltam = [n for n in nomes if n not in {d['id'] for d in devs}]
        if faltam: raise Erro(f'unknown device: {faltam[0]}', f'list the ids with: {con.nome} get devices')
        return [d for d in devs if d['id'] in nomes]

    @con.comando('get', 'devices', 'list the devices (cpu, gpu, npu…) with their backends', apelidos=('device',), colunas=COLUNAS, campos=CAMPOS_DISPOSITIVO, opcoes=())
    def _get(nomes, opcoes, resto): return achar(nomes)

    @con.comando('describe', 'device', 'everything about one device', campos=CAMPOS_DISPOSITIVO, opcoes=())
    def _describe(nomes, opcoes, resto):
        if not nomes: raise Erro('missing device id', f'list the ids with: {con.nome} get devices')
        return achar(nomes[:1])[0]

    @con.comando('scan', 'devices', 'take the inventory now; --file <file.json> writes it there (without it, only shows)', campos=CAMPOS_DISPOSITIVO, opcoes=('file',))
    def _scan(nomes, opcoes, resto):
        alvo = _arquivo(opcoes); inv = levantar()
        if alvo is None: return inv
        _gravar_json(alvo, inv)
        return {'file': common.sanitizar(os.path.abspath(alvo)), 'device_count': len(inv['devices'])}

    def _ia(nomes, opcoes):
        from hw_ai_probe import ai
        segundos = _segundos(opcoes, ai.SEGUNDOS_POR_MEDIDA); alvo = _arquivo(opcoes)     # os erros de opção antes de medir
        inv = levantar(); ids = [d['id'] for d in achar(nomes, inv)] if nomes else None
        r = ai.medir(inv, common.Ctx(), ids, segundos=segundos)
        if r.get('power_source') == 'battery':
            _avisar({'source': 'power', 'problem': 'the machine is on battery: the measurements can be 30-60% lower',
                     'hint': 'plug it in to compare with other runs'})
        if alvo: _gravar_json(alvo, r)
        return r

    @con.comando('get', 'capability', 'the declared AI capability of each chip: int8 and fp16 TOPS, memory bandwidth, memory for AI '
                 '(fast: nothing runs on the chips)', apelidos=('capabilities',),
                 colunas=('device', 'name', 'declared_int8_tops', 'declared_fp16_tops', 'declared_memory_bandwidth_gb_s', 'memory_mb'),
                 campos=CAMPOS_CAPACIDADE, opcoes=())
    def _capacidade(nomes, opcoes, resto):
        from hw_ai_probe import ai
        inv = levantar(); ids = {d['id'] for d in achar(nomes, inv)}
        return [x for x in ai.declarada(inv, ctx=common.Ctx()) if x['device'] in ids]

    @con.comando('run', 'benchmark', 'quick benchmark: memory | disk --folder <folder> (optional --size-mb N) | ai [device...] '
                 '(--seconds N per test, --file <f.json>; TOPS, bandwidth and the AI score of each chip and the machine; heavy: '
                 'it warms every chip, so run it when the GPU is idle); always self-checked', colunas=COLUNAS_IA, campos={**CAMPOS_MEDIDA, **CAMPOS_IA}, opcoes=('file', 'seconds', 'folder', 'size_mb'))
    def _run(nomes, opcoes, resto):
        if not nomes or nomes[0] not in BENCHMARKS:
            raise Erro(f'unknown benchmark: {nomes[0]}' if nomes else 'missing benchmark name', f'available: {", ".join(BENCHMARKS)}')
        if nomes[0] == 'ai': return _ia(nomes[1:], opcoes)
        tam = _tamanho(opcoes)
        if nomes[0] == 'memory': return benchmarks.memoria(**({'tamanho_mb': tam} if tam else {}))
        pasta = opcoes.get('folder'); pasta = None if pasta is True else pasta
        return benchmarks.disco(pasta, **({'tamanho_mb': tam} if tam else {}))


def _avisar(w):
    """um aviso de fonte do sistema na saída de erro: 'warning: fonte: problema (hint: o que fazer)'; o JSON da saída não muda"""
    print(f"warning: {w['source']}: {w['problem']} (hint: {w['hint']})", file=sys.stderr)


def _arquivo(opcoes):
    """o caminho do --file (None sem a opção); --file sem caminho é erro (não é ignorado em silêncio)"""
    alvo = opcoes.get('file')
    if alvo is True: raise Erro('missing file after --file', 'use --file <file.json>')
    return alvo


def _gravar_json(alvo, dado):
    """grava o JSON onde mandaram, criando a pasta que faltar (o mesmo para todo comando com --file)"""
    try:
        os.makedirs(os.path.dirname(os.path.abspath(alvo)), exist_ok=True)
        with open(alvo, 'w', encoding='utf-8') as f: json.dump(dado, f, ensure_ascii=False, indent=1, default=str)
    except OSError as e: raise Erro(f'could not write the file: {e.strerror or e}', 'choose a writable path for --file') from None


def _segundos(opcoes, padrao):
    v = opcoes.get('seconds')
    if v is None: return padrao
    try: s = float(v)
    except (TypeError, ValueError): s = 0
    if v is True or s <= 0: raise Erro(f'invalid --seconds: {v}', 'use a positive number of seconds per test, e.g. --seconds 2')
    return s


# ---------------- sentinela: execuções, saúde e o log auditável ----------------
CAMPOS_EXECUCAO = {'run': 'the run name or id', 'status': 'ok, error, running, stalled or lost', 'task': 'what kind of job', 'device': 'where it ran',
                   'started_at': 'start time (ISO 8601 UTC)', 'elapsed_s': 'seconds so far (or in total)', 'expected_s': 'seconds it was expected to take',
                   'error_class': 'out_of_memory, timeout, device_lost, device_error, missing_file, interrupted, nonzero_exit or unknown',
                   'problem': 'why it is stalled or lost, or the end of the error message'}
CAMPOS_SAUDE = {'log': 'the log read', 'run_count': 'runs in the log', 'ok_count': 'finished well', 'error_count': 'finished with an error',
                'running_count': 'running and alive', 'stalled_count': 'no heartbeat for too long, or far beyond the expected time', 'lost_count': 'its process is gone without an end event',
                'healthy': 'true when nothing is stalled or failed', 'problems': 'the stalled and failed runs, each with the fields below',
                **CAMPOS_EXECUCAO}
CAMPOS_EVENTO = {'event_at': 'time of the event (ISO 8601 UTC)', 'run': 'the run', 'event': 'start, heartbeat, end or error', 'elapsed_s': 'seconds since start',
                 'message': 'heartbeat text or error message', 'error_class': 'see explain runs', 'exit_code': 'exit code of a command',
                 'status': 'end event only: ok (the run finished without error)',
                 'pid': 'start and process events: the process id being watched',
                 'pid_started_at': 'start and process events: when that process started (ISO 8601 UTC), so a reused pid is not mistaken for it',
                 'heartbeat_max_s': 'start event: seconds without a heartbeat before the run counts as stalled'}


def _log(opcoes):
    v = opcoes.get('log')
    if not v or v is True: raise Erro('missing --log', 'point to the JSONL log of the runs: --log <file.jsonl> (the program that uses the library knows where its own is)')
    return str(v)


def registrar_uso(con):
    """o uso agora (RAM, cada GPU e NPU) — hw_ai_probe.usage"""
    @con.comando('get', 'usage', 'what is in use now: system memory, the CPU, and each GPU and NPU (busiest engine %, memory in use, '
                 'temperature, clock)',
                 colunas=('device', 'name', 'utilization_pct', 'memory_used_mb', 'shared_memory_used_mb', 'memory_mb', 'temperature_c', 'clock_mhz'),
                 campos={'device': 'memory, cpu.0, or the generic id (gpu.0, npu.0…)', 'name': 'commercial name (system memory for the memory row)',
                         'utilization_pct': 'memory: % in use; cpu: % utility on Windows, busy share of /proc/stat on Linux; gpu/npu: the busiest engine',
                         'memory_used_mb': 'memory in use (dedicated, for a GPU)', 'shared_memory_used_mb': 'system memory the GPU/NPU is using',
                         'memory_mb': 'memory size (dedicated, for a discrete GPU; the same field as in get devices)',
                         'temperature_c': 'degrees Celsius now (cpu: the hottest ACPI thermal zone on Windows, which may be near the CPU rather '
                                          'than in it; the CPU sensor on Linux; gpu: its plugin); null when the system does not report it',
                         'pcie_generation': 'PCIe generation of the link now (drops when idle to save power; if it stays low '
                                            'under load, the card sits in a slower slot or riser)',
                         'pcie_lane_count': 'PCIe lanes of the link now',
                         'clock_mhz': 'clock now in MHz (cpu: frequency × % performance on Windows, cpufreq average on Linux; gpu: its plugin); '
                                      'null when unknown'}, opcoes=())
    def _uso(nomes, opcoes, resto):
        from hw_ai_probe import usage
        return [x for x in usage.ler(avisar=_avisar) if not nomes or x['device'] in nomes]   # a fonte que falha avisa no stderr


def registrar_config(con):
    """a configuração da lib (~/.hw-ai-probe/config.json, ou HW_AI_PROBE_CONFIG): o Python de cada backend que mora noutro ambiente
    (backend_python) e as pastas onde procurar ambientes Python (python_search)"""
    @con.comando('get', 'config', 'the library configuration: the Python of each backend and the folders searched for Python environments',
                 campos={'file': 'the configuration file', 'backend_python': 'backend → the Python that has its module',
                         'python_search': 'folders whose environments are tested for each backend module'}, opcoes=())
    def _config(nomes, opcoes, resto):
        return common.sanitizar({'file': common.caminho_config(), 'backend_python': {}, 'python_search': [], **common.ler_config()})

    @con.comando('set', 'backend-python', 'the Python that has a backend module (e.g. OpenVINO in its own environment): set backend-python <backend> <python>', opcoes=())
    def _backend_python(nomes, opcoes, resto):
        from hw_ai_probe.inventory import backends
        com_modulo = ', '.join(n for n, m in backends.descobrir() if getattr(m, 'MODULO', None))
        if len(nomes) != 2: raise Erro('missing backend or python', f'usage: {con.nome} set backend-python <backend> <python>  (backends: {com_modulo})')
        if not os.path.isfile(nomes[1]): raise Erro(f'python not found: {nomes[1]}', 'give the full path of python(.exe) inside the environment')
        d = common.ler_config(); d.setdefault('backend_python', {})[nomes[0]] = nomes[1]
        return common.sanitizar({'file': common.gravar_config(d), **d})

    @con.comando('set', 'python-search', 'folders whose Python environments are tested for each backend module: set python-search <folder> [folder...] '
                 '[--add: keep the ones already there]', opcoes=('add',))
    def _python_search(nomes, opcoes, resto):
        if not nomes: raise Erro('missing folder', f'usage: {con.nome} set python-search <folder> [folder...]')
        falta = [n for n in nomes if not os.path.isdir(n)]
        if falta: raise Erro(f'folder not found: {falta[0]}', 'give folders that hold Python environments (each with Scripts/python.exe or bin/python)')
        d = common.ler_config()                              # --add: soma às que já estavam, sem repetir
        d['python_search'] = list(dict.fromkeys([*(d.get('python_search') or []), *nomes])) if opcoes.get('add') else list(nomes)
        return common.sanitizar({'file': common.gravar_config(d), **d})


def registrar_sentinela(con):
    from hw_ai_probe import sentinel

    @con.comando('get', 'runs', 'the runs in a log and the state of each one: --log <file.jsonl>', apelidos=('run',),
                 colunas=('run', 'status', 'task', 'device', 'elapsed_s', 'problem'), campos=CAMPOS_EXECUCAO, opcoes=('log',))
    def _runs(nomes, opcoes, resto):
        return common.sanitizar([r for r in sentinel.saude(_log(opcoes)) if not nomes or r['run'] in nomes])

    @con.comando('get', 'health', 'health check of the runs in a log (stalled and failed ones): --log <file.jsonl>', campos=CAMPOS_SAUDE, opcoes=('log',))
    def _saude(nomes, opcoes, resto):
        arq = _log(opcoes); rs = sentinel.saude(arq); conta = {k: sum(r['status'] == k for r in rs) for k in ('ok', 'error', 'running', 'stalled', 'lost')}
        problemas = [r for r in rs if r['status'] in ('error', 'stalled', 'lost')]
        return common.sanitizar({'log': arq, 'run_count': len(rs), **{f'{k}_count': n for k, n in conta.items()}, 'healthy': not problemas, 'problems': problemas})   # sem a pasta do usuário

    @con.comando('logs', 'run', 'the events of one run (auditable JSONL): logs run <run> --log <file.jsonl> [--follow]', campos=CAMPOS_EVENTO, opcoes=('log', 'follow'))
    def _logs(nomes, opcoes, resto):
        import time
        arq = _log(opcoes)
        if not nomes: raise Erro('missing run', 'list the runs with: get runs --log <file.jsonl>')
        evs = sentinel.eventos(arq, nomes[0])
        if not evs and not opcoes.get('follow'): raise Erro(f'unknown run: {nomes[0]}', 'list the runs with: get runs --log <file.jsonl>')
        if opcoes.get('follow'):
            visto = 0
            while True:
                for e in evs[visto:]: print(json.dumps(common.sanitizar(e), ensure_ascii=False), flush=True)   # sem a pasta do usuário também aqui
                visto = len(evs)
                if evs and evs[-1].get('event') in ('end', 'error'): return None
                time.sleep(1); evs = sentinel.eventos(arq, nomes[0])
        return common.sanitizar(evs)
