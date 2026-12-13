"""Sentinela das execuções: mede o tempo gasto, diz se a execução ficou travada e registra os erros,
em logs auditáveis por uma IA. Isolado do resto da lib (só a biblioteca
padrão): pode virar uma lib própria no dia em que alguém quiser só ele. Sem estado: tudo vai para o log JSONL que quem chama indicar.

  with Execucao(log, 'job-1', task='task-a', device='gpu.0', expected_s=60, batimento_max_s=120) as ex:
      ...; ex.batimento('frame 10/49')
  vigiar_processo(log, 'job-1', [cmd...], expected_s=60, timeout_s=600)   → cada linha da saída é um sinal de vida
  saude(log)        → o estado de cada execução: ok, error, running, stalled (sem sinal de vida ou muito além do previsto)
  eventos(log, run) → os eventos de uma execução (para auditar)

Eventos (em inglês, um por linha): start, heartbeat, end (status ok), error (error_class, message, exit_code)."""
import collections, datetime, json, os, queue, re, subprocess, threading, time

FATOR_LENTO = 3.0                 # passou de 3× o tempo previsto sem terminar: travada
BATIMENTO_RECENTE_S = 60          # sinal de vida mais novo que isso segura o 'lost' (os netos do processo ainda escrevem)
DIFERENCA_INICIO_S = 2.0          # o pid com outra hora de nascimento é outro processo (o Windows reaproveita pids)
CODIGO_TEMPO_ESGOTADO = 124       # o mesmo código do timeout do coreutils
LINHAS_PARA_CLASSIFICAR = 40      # as últimas linhas da saída que explicam o erro
TAMANHO_MENSAGEM = 300

CLASSES = (  # (classe, padrões) — a primeira que casar vence; ordem importa: "CUDA error: out of memory" é falta de memória
    ('interrupted', (r'KeyboardInterrupt',)),
    ('timeout', (r'TimeoutError', r'timed out', r'\btimeout\b', r'passou de \d')),
    ('out_of_memory', (r'out of memory', r'MemoryError', r'bad_alloc', r'OutOfMemory', r'not enough memory', r'ERROR_NOT_ENOUGH_MEMORY')),
    ('device_lost', (r'device lost', r'device removed', r'nvlddmkm', r'DXGI_ERROR_DEVICE', r'VK_ERROR_DEVICE_LOST')),
    ('device_error', (r'CUDA error', r'illegal memory access', r'CL_[A-Z_]+', r'VK_ERROR_', r'cuDNN error')),
    ('missing_file', (r'FileNotFoundError', r'No such file', r'cannot find the (file|path)')),
)


def classificar(texto):
    """a classe do erro pelo texto (exceção ou fim da saída); 'unknown' quando nenhum padrão casa"""
    for classe, padroes in CLASSES:
        if any(re.search(p, texto or '', re.I) for p in padroes): return classe
    return 'unknown'


def _iso(t): return datetime.datetime.fromtimestamp(t, datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')   # ISO 8601 UTC com Z


def _iso_ou_none(t): return _iso(t) if t is not None else None


def _t(iso): return datetime.datetime.fromisoformat(iso.replace('Z', '+00:00')).timestamp()


def _gravar(log, evento):
    os.makedirs(os.path.dirname(os.path.abspath(log)), exist_ok=True)
    with open(log, 'a', encoding='utf-8') as f: f.write(json.dumps(evento, ensure_ascii=False) + '\n')


class Execucao:
    """uma execução vigiada: start ao entrar, heartbeat a cada batimento(), end ou error ao sair (o erro segue adiante)"""
    def __init__(self, log, run, task=None, device=None, expected_s=None, batimento_max_s=None, relogio=time.time):
        self.log, self.run, self.relogio = log, run, relogio
        self.extra = {k: v for k, v in (('task', task), ('device', device), ('expected_s', expected_s), ('heartbeat_max_s', batimento_max_s))
                      if v is not None}
        self.t0 = None

    def _evento(self, evento, **campos):
        agora = self.relogio()
        e = {'event_at': _iso(agora), 'run': self.run, 'event': evento}
        if self.t0 is not None and evento != 'start': e['elapsed_s'] = round(agora - self.t0, 1)
        e.update({k: v for k, v in campos.items() if v is not None}); _gravar(self.log, e)

    def __enter__(self):
        self.t0 = self.relogio()                             # o pid e a hora em que o processo nasceu (a saúde confere se ainda vive)
        self._evento('start', pid=os.getpid(), pid_started_at=_iso_ou_none(inicio_do_processo(os.getpid())), **self.extra); return self

    def processo(self, pid):
        """o processo que faz o trabalho (o filho do vigiar_processo): é ele que a saúde confere"""
        self._evento('process', pid=pid, pid_started_at=_iso_ou_none(inicio_do_processo(pid)))

    def batimento(self, mensagem=None):
        self._evento('heartbeat', message=(mensagem or None) and str(mensagem)[:TAMANHO_MENSAGEM])

    def erro(self, texto, exit_code=None, classe=None):
        self._evento('error', error_class=classe or classificar(texto), message=(texto or '')[-TAMANHO_MENSAGEM:] or None, exit_code=exit_code)

    def fim(self): self._evento('end', status='ok')

    def __exit__(self, tipo, valor, tb):
        if tipo is None: self.fim()
        else: self.erro(f'{tipo.__name__}: {valor}' if str(valor) else tipo.__name__)
        return False


def _encerrar_arvore(pid):
    """o processo que ESTA lib abriu e os filhos dele, pelo PID (nunca por nome)"""
    if os.name == 'nt': subprocess.run(['taskkill', '/PID', str(pid), '/T', '/F'], capture_output=True)
    else:
        import signal
        try: os.killpg(os.getpgid(pid), signal.SIGKILL)
        except OSError: pass


def vigiar_processo(log, run, cmd, task=None, device=None, expected_s=None, timeout_s=None, batimento_max_s=None, cwd=None, env=None,
                    batimento_a_cada_s=0.0, eco=None, arquivo_saida=None):
    """roda o comando vigiado: cada linha da saída é um sinal de vida (no máximo um por batimento_a_cada_s); passou de timeout_s,
    encerra a árvore pelo PID e devolve CODIGO_TEMPO_ESGOTADO; código diferente de zero vira erro classificado pela saída.
    eco: uma função que recebe cada linha (sem o fim de linha), para a saída continuar aparecendo a quem chamou (ex.: print)
    arquivo_saida: o stdout vai inteiro para esse arquivo (o RESULTADO do programa, ex.: um JSON) e o stderr é que é vigiado"""
    ex = Execucao(log, run, task=task, device=device, expected_s=expected_s, batimento_max_s=batimento_max_s); ex.__enter__()
    extra = {} if os.name == 'nt' else {'start_new_session': True}
    resultado = open(arquivo_saida, 'w', encoding='utf-8') if arquivo_saida else None
    try:
        p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=resultado or subprocess.PIPE, stderr=subprocess.PIPE if resultado else subprocess.STDOUT,
                             text=True, encoding='utf-8', errors='replace', bufsize=1, **extra)
    except BaseException:
        if resultado: resultado.close()
        raise
    ex.processo(p.pid)
    vigiado = p.stderr if resultado else p.stdout
    linhas, fim = queue.Queue(), collections.deque(maxlen=LINHAS_PARA_CLASSIFICAR)
    leitor = threading.Thread(target=lambda: [linhas.put(l) for l in vigiado] and None, daemon=True); leitor.start()
    try: return _acompanhar(p, ex, linhas, fim, leitor, eco, batimento_a_cada_s, timeout_s)
    finally:
        if resultado: resultado.close()


def _acompanhar(p, ex, linhas, fim, leitor, eco, batimento_a_cada_s, timeout_s):
    """o laço do vigia: sinais de vida pela saída vigiada, o limite de tempo e o fim (ok ou erro classificado)"""
    t0, ultimo = time.time(), 0.0
    while True:
        try: l = linhas.get(timeout=.2)
        except queue.Empty: l = None
        if l is not None:
            fim.append(l.rstrip())
            if eco: eco(l.rstrip('\r\n'))
            if time.time() - ultimo >= batimento_a_cada_s: ex.batimento(l.strip()); ultimo = time.time()
        elif p.poll() is not None and not leitor.is_alive() and linhas.empty(): break
        if timeout_s is not None and time.time() - t0 > timeout_s and p.poll() is None:
            _encerrar_arvore(p.pid); p.wait()
            ex.erro(f'TimeoutError: passed {timeout_s} s; stopped pid {p.pid} and its children', classe='timeout')
            return CODIGO_TEMPO_ESGOTADO
    cod = p.wait()
    if cod == 0: ex.fim()
    else:
        texto = '\n'.join(fim); classe = classificar(texto)
        ex.erro(texto, exit_code=cod, classe=classe if classe != 'unknown' else 'nonzero_exit')
    return cod


def eventos(log, run=None):
    """os eventos do log (de uma execução, se 'run'); linha quebrada é pulada"""
    if not os.path.exists(log): return []
    out = []
    with open(log, encoding='utf-8', errors='replace') as f: linhas = f.readlines()
    for linha in linhas:
        try: e = json.loads(linha)
        except ValueError: continue
        if isinstance(e, dict) and (run is None or e.get('run') == run): out.append(e)
    return out


def _kernel32():
    import ctypes
    k = ctypes.WinDLL('kernel32', use_last_error=True)
    k.OpenProcess.restype = ctypes.c_void_p; k.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_bool, ctypes.c_uint32]
    k.CloseHandle.argtypes = [ctypes.c_void_p]
    k.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
    k.GetProcessTimes.argtypes = [ctypes.c_void_p] + [ctypes.POINTER(ctypes.c_uint64)] * 4
    return k


def inicio_do_processo(pid):
    """a hora em que o processo nasceu (segundos desde 1970), para não confundir um pid reaproveitado; None se não dá para saber"""
    try:
        if os.name == 'nt':
            import ctypes
            k = _kernel32(); h = k.OpenProcess(0x1000, False, int(pid))          # PROCESS_QUERY_LIMITED_INFORMATION
            if not h: return None
            try:
                criado, x1, x2, x3 = (ctypes.c_uint64() for _ in range(4))
                if not k.GetProcessTimes(h, ctypes.byref(criado), ctypes.byref(x1), ctypes.byref(x2), ctypes.byref(x3)): return None
                return round(criado.value / 1e7 - 11644473600, 1)                # FILETIME (100 ns desde 1601) → 1970
            finally: k.CloseHandle(h)
        with open(f'/proc/{int(pid)}/stat', encoding='utf-8') as f: campos = f.read().rsplit(')', 1)[1].split()
        with open('/proc/stat', encoding='utf-8') as f: boot = next(int(l.split()[1]) for l in f if l.startswith('btime'))
        return round(boot + int(campos[19]) / os.sysconf('SC_CLK_TCK'), 1)
    except (OSError, ValueError, IndexError, StopIteration, AttributeError): return None


def processo_vivo(pid, inicio=None):
    """o processo ainda existe (e, se 'inicio' foi dado, é o mesmo: nasceu na mesma hora)? Windows: OpenProcess + GetExitCodeProcess;
    outros: sinal 0"""
    if os.name == 'nt':
        import ctypes
        k = _kernel32(); h = k.OpenProcess(0x1000, False, int(pid))
        if not h: return ctypes.get_last_error() == 5                              # sem permissão para olhar: existe
        try:
            codigo = ctypes.c_ulong()
            vivo = bool(k.GetExitCodeProcess(h, ctypes.byref(codigo))) and codigo.value == 259   # STILL_ACTIVE
        finally: k.CloseHandle(h)
    else:
        try: os.kill(int(pid), 0); vivo = True
        except ProcessLookupError: vivo = False
        except PermissionError: vivo = True
    if vivo and inicio is not None:
        agora = inicio_do_processo(pid)
        if agora is not None and abs(agora - inicio) > DIFERENCA_INICIO_S: return False   # o pid foi reaproveitado por outro processo
    return vivo


def saude(log, agora=None, vivo=None):
    """o estado de cada execução do log: ok, error, running, stalled ou lost (o processo sumiu sem fim), com o motivo, na
    ordem em que começaram"""
    agora = time.time() if agora is None else agora; vivo = vivo or processo_vivo; por_run = {}
    for e in eventos(log): por_run.setdefault(e.get('run'), []).append(e)
    out = []
    for run, evs in por_run.items():
        ini = next((e for e in evs if e.get('event') == 'start'), evs[0]); ult = evs[-1]
        r = {'run': run, 'task': ini.get('task'), 'device': ini.get('device'), 'started_at': ini.get('event_at'), 'expected_s': ini.get('expected_s')}
        if ult.get('event') == 'end': r.update(status='ok', elapsed_s=ult.get('elapsed_s'))
        elif ult.get('event') == 'error':
            r.update(status='error', elapsed_s=ult.get('elapsed_s'), error_class=ult.get('error_class'), problem=ult.get('message'))
        else:
            decorrido = round(agora - _t(ini['event_at']), 1); parado = round(agora - _t(ult['event_at']), 1); r.update(status='running', elapsed_s=decorrido)
            ev_pid = next((e for e in reversed(evs) if e.get('event') in ('process', 'start') and e.get('pid')), None)
            if ev_pid and parado > BATIMENTO_RECENTE_S and not vivo(ev_pid['pid'], _t(ev_pid['pid_started_at']) if ev_pid.get('pid_started_at') else None):
                r.update(status='lost', problem=f'process {ev_pid["pid"]} is gone without an end event')
            elif ini.get('heartbeat_max_s') and parado > ini['heartbeat_max_s']:
                r.update(status='stalled', problem=f'no heartbeat for {parado:.0f} s (limit {ini["heartbeat_max_s"]} s)')
            elif ini.get('expected_s') and decorrido > FATOR_LENTO * ini['expected_s']:
                r.update(status='stalled', problem=f'running for {decorrido:.0f} s, expected {ini["expected_s"]} s')
        out.append(r)
    return out
