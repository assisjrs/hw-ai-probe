"""Peças comuns do inventário: o contexto (como rodar comandos, importar módulos, achar ferramentas e ler arquivos, tudo
substituível nos testes), o formato de um dispositivo, casar o que um plugin achou com o que o sistema listou, numerar os ids e tirar
dados pessoais. Só biblioteca padrão. Aqui não há marca: o tipo vem da classe do dispositivo ou de palavras genéricas."""
import glob, json, os, platform, re, shutil, subprocess, sys, threading

ORDEM_TIPOS = ('cpu', 'gpu', 'npu')           # a lista sai nessa ordem; o resto (unknown…) vem depois
TEMPO_PADRAO_S = 60
_NOME_NPU = re.compile(r'\b(npu|vpu|tpu|neural|inference)\b', re.I)
_PASTA_FERRAMENTAS_WINDOWS = ('System32',)


def _roda_padrao(cmd, timeout=TEMPO_PADRAO_S):
    """a saída do comando, ou None se não existe, falhou ou demorou"""
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=timeout)
    except (OSError, subprocess.SubprocessError): return None
    return r.stdout if r.returncode == 0 else None


def _importar_padrao(nome):
    import importlib
    try: return importlib.import_module(nome)
    except Exception: return None                                  # noqa: BLE001 — módulo ausente ou quebrado: o plugin some


def _achar_padrao(nome):
    achado = shutil.which(nome)
    if achado or platform.system() != 'Windows': return achado
    for pasta in _PASTA_FERRAMENTAS_WINDOWS:                       # ferramentas de driver costumam ficar fora do PATH
        p = os.path.join(os.environ.get('SystemRoot', 'C:\\Windows'), pasta, nome + '.exe')
        if os.path.exists(p): return p
    return None


# o módulo de um backend pode morar noutro Python (o OpenVINO num ambiente só dele). Quem diz qual: HW_AI_PROBE_PYTHON_<BACKEND>;
# depois o arquivo de configuração da lib (backend_python); depois a busca nas pastas de python_search (cada ambiente testado uma vez)
SONDA = ('import importlib.util, json, sys; print(json.dumps({m: importlib.util.find_spec(m) is not None for m in sys.argv[1:]}))')
EXECUTAVEIS_PYTHON = ('Scripts/python.exe', 'bin/python')
TEMPO_SONDA_S = 30


def modulos_sondados():
    """os módulos Python que os plugins de backend usam (a constante MODULO de cada um): numa sonda só, todos"""
    from hw_ai_probe.inventario import backends
    return [m.MODULO for _, m in backends.descobrir() if getattr(m, 'MODULO', None)]


def caminho_config():
    return os.environ.get('HW_AI_PROBE_CONFIG') or os.path.join(os.path.expanduser('~'), '.hw-ai-probe', 'config.json')


def ler_config():
    try:
        with open(caminho_config(), encoding='utf-8-sig') as f: d = json.load(f)
    except (OSError, ValueError): return {}
    return d if isinstance(d, dict) else {}


def gravar_config(d):
    arq = caminho_config(); os.makedirs(os.path.dirname(arq), exist_ok=True); tmp = arq + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f: json.dump(d, f, ensure_ascii=False, indent=1)
    os.replace(tmp, arq)
    return arq


class Ctx:
    """tudo o que o levantamento toca no mundo de fora; os testes trocam cada peça por uma falsa"""
    def __init__(self, sistema=None, roda=None, importar=None, achar=None, raiz=None, instrucoes_windows=None, usuario=None, host=None, home=None,
                 config=None, dxgi=None, dxcore=None, registro=None, memoria=None, nucleos=None, pcie=None, cache_mb=None,
                 classes_de_nucleo=None):
        self.sistema = sistema or platform.system()
        self.maquina = platform.machine(); self.release = platform.release()
        self.roda = roda or _roda_padrao
        self.importar = importar or _importar_padrao
        self.achar = achar or _achar_padrao
        self.raiz = raiz or os.path.abspath(os.sep)
        self.instrucoes_windows = instrucoes_windows
        self.usuario = usuario if usuario is not None else (os.environ.get('USERNAME') or os.environ.get('USER') or '')
        self.host = host if host is not None else platform.node()
        self.home = home if home is not None else os.path.expanduser('~')
        self.config = ler_config() if config is None else config
        if dxgi is None:                                    # os adaptadores de vídeo pelo DXGI (só no Windows; procurado na hora)
            from hw_ai_probe.inventario import dxgi as _dxgi
            dxgi = (lambda: _dxgi.listar()) if self.sistema == 'Windows' else (lambda: [])
        self.dxgi = dxgi
        if dxcore is None:                                  # o DXCore (integrada? e os NPUs), procurado na hora
            from hw_ai_probe.inventario import dxcore as _dxcore
            dxcore = (lambda: _dxcore.listar()) if self.sistema == 'Windows' else (lambda: [])
        self.dxcore = dxcore
        self.registro = registro or _registro_padrao       # um valor do registro do Windows (HKLM), ou None
        self.memoria = memoria or _memoria_padrao          # a RAM pela API direta (a mesma leitura do get usage)
        self.nucleos = nucleos or _nucleos_padrao          # os núcleos físicos da CPU pela API do sistema (ou None)
        self.cache_mb = cache_mb or _cache_padrao          # o maior cache do processador, em MB (ou None)
        self.classes_de_nucleo = classes_de_nucleo or _classes_padrao   # {classe de eficiência: núcleos} (CPU híbrida), ou None
        if pcie is None:                                    # o link PCIe de cada dispositivo (Windows: cfgmgr32), por id PnP
            from hw_ai_probe.inventario import windows as _win
            pcie = _win.links_pcie if self.sistema == 'Windows' else (lambda: {})
        self.pcie = pcie
        self._aceitos = {}
        self._sondados = {}
        self._trava_avisos = threading.Lock()
        self.avisos = []                                    # as fontes que falharam ou voltaram vazias (o inventário não degrada calado)

    def avisar(self, fonte, problema, dica):
        """uma fonte do sistema falhou ou voltou vazia quando não devia: entra em 'warnings' do inventário, com o que fazer"""
        with self._trava_avisos:                            # os coletores rodam em threads
            if not any(a['source'] == fonte for a in self.avisos): self.avisos.append({'source': fonte, 'problem': problema, 'hint': dica})

    def python_de(self, backend, modulo, aceita=None):
        """o Python que tem o módulo do backend (ou None): a variável, a configuração, a busca. aceita: (codigo,
        funcao) — na busca, o ambiente só serve se o JSON que o codigo imprime passar na funcao (a capacidade, não só o nome do módulo:
        um onnxruntime sem DirectML não serve ao directml)"""
        p = os.environ.get('HW_AI_PROBE_PYTHON_' + backend.upper()) or (self.config.get('backend_python') or {}).get(backend)
        if p: return p
        candidatos = [sys.executable]                          # o próprio Python primeiro: a lib no mesmo ambiente do runtime
        for pasta in self.config.get('python_search') or []:
            candidatos += sorted(x for rel in EXECUTAVEIS_PYTHON for x in glob.glob(os.path.join(glob.escape(pasta), '*', *rel.split('/'))))
        for py in dict.fromkeys(candidatos):
            if modulo not in self._sondados.get(py, {}):       # sonda de novo o módulo que o cache ainda não tem (e junta)
                mods = list(dict.fromkeys([*modulos_sondados(), modulo])) if py not in self._sondados else [modulo]
                try: novos = json.loads((self.roda([py, '-I', '-c', SONDA, *mods], TEMPO_SONDA_S) or '').strip().splitlines()[-1])
                except (ValueError, IndexError): novos = {}
                self._sondados[py] = {**self._sondados.get(py, {}), **{m: bool(novos.get(m)) for m in mods}}
            if self._sondados[py].get(modulo) and self._aceita(py, backend, aceita): return py
        return None

    def _aceita(self, py, backend, aceita):
        if not aceita: return True
        if (py, backend) not in self._aceitos:
            try: v = json.loads((self.roda([py, '-I', '-c', aceita[0]], TEMPO_SONDA_S) or '').strip().splitlines()[-1])
            except (ValueError, IndexError): v = None
            try: self._aceitos[(py, backend)] = bool(v is not None and aceita[1](v))
            except Exception: self._aceitos[(py, backend)] = False   # noqa: BLE001
        return self._aceitos[(py, backend)]

    def noutro_python(self, backend, modulo, codigo, timeout=TEMPO_PADRAO_S, aceita=None):
        """roda 'codigo' no Python do backend e devolve o JSON da última linha (ou None)"""
        py = self.python_de(backend, modulo, aceita)
        if not py: return None
        try: return json.loads((self.roda([py, '-I', '-c', codigo], timeout) or '').strip().splitlines()[-1])   # -I: sem a pasta atual no import
        except (ValueError, IndexError): return None

    def caminho(self, rel): return os.path.join(self.raiz, *rel.split('/'))

    def ler(self, rel):
        try:
            with open(self.caminho(rel), encoding='utf-8', errors='replace') as f: return f.read()
        except OSError: return None

    def listar(self, rel):
        try: return sorted(os.listdir(self.caminho(rel)))
        except OSError: return []


def dispositivo(tipo, **campos):
    """um dispositivo no formato do esquema (id é posto no fim, por atribuir_ids)"""
    d = {'id': None, 'type': tipo, 'identified': True, 'vendor': None, 'name': None, 'model': None, 'driver_version': None,
         'firmware_version': None, 'memory_mb': None, 'shared_memory': False, 'max_pcie_generation': None, 'max_pcie_lane_count': None,
         'instructions': [], 'precisions': [], 'backends': [], 'hint': None, 'raw': {}}
    d.update(campos); return d


def tipo_por_texto(texto):
    """npu por palavras genéricas do nome (neural, npu, vpu…); None se o texto não diz"""
    return 'npu' if texto and _NOME_NPU.search(texto) else None


def _registro_padrao(chave, valor):
    """HKLM\\<chave>\\<valor> pela biblioteca padrão (winreg); fora do Windows ou sem acesso, None"""
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, chave) as k: return winreg.QueryValueEx(k, valor)[0]
    except (ImportError, OSError): return None


def _classes_padrao():
    if os.name != 'nt': return None                             # no Linux, o coletor lê o /sys direto (cpu_core, cpu_atom)
    from hw_ai_probe.inventario import windows
    return windows.nucleos_por_eficiencia()


def _cache_padrao():
    """o maior cache do processador desta máquina, em MB (Windows: GetLogicalProcessorInformation; Linux: /sys), ou None"""
    try:
        if os.name == 'nt':
            from hw_ai_probe.inventario import windows
            return windows.cache_maior_mb()
        from hw_ai_probe.inventario import linux
        def ler(rel):
            try:
                with open(os.path.join(os.sep, *rel.split('/')), encoding='utf-8') as f: return f.read()
            except OSError: return None
        def listar(rel):
            try: return os.listdir(os.path.join(os.sep, *rel.split('/')))
            except OSError: return []
        return linux.cache_maior_mb(ler, listar)
    except Exception: return None                               # noqa: BLE001


def _nucleos_padrao():
    if os.name != 'nt': return None
    from hw_ai_probe.inventario import windows
    return windows.nucleos_fisicos()


def _memoria_padrao():
    from hw_ai_probe import uso                           # a leitura direta mora no uso (uma só, DRY)
    return uso._memoria()


def cpu_basica(ctx):
    """quando o sistema não respondeu: o que a biblioteca padrão sabe"""
    nome = platform.processor() or 'unknown CPU'
    return dispositivo('cpu', name=nome, precisions=['fp32'], identified=False, raw={'thread_count': os.cpu_count()})


# ---------------- casar o que o plugin achou com o que o sistema listou ----------------
def _tokens(nome):
    sem = re.sub(r'\([^)]*\)', ' ', nome or '')                    # (R), (TM), (iGPU)…
    return set(re.findall(r'[a-z0-9]+', sem.lower()))


def nomes_casam(a, b):
    ta, tb = _tokens(a), _tokens(b)
    return bool(ta and tb) and (ta <= tb or tb <= ta)


def _une(a, b):
    return list(a) + [x for x in b if x not in a]


def integrar(devs, achados):
    """cada achado de plugin entra no dispositivo do mesmo tipo e nome (um dispositivo por achado de cada backend, na ordem);
    o que o sistema já disse não é sobrescrito, listas se unem; o que o sistema não listou vira dispositivo novo.
    Achado com 'all': True vale para todos os dispositivos do tipo (o backend não separa os adaptadores)."""
    usados = set()
    for a in achados:
        nome_backend = a['backend']['name']
        if a.get('all'):
            for d in devs:
                if d['type'] == a['type'] and a['backend'] not in d['backends']: d['backends'].append(dict(a['backend']))
            continue
        livres = [i for i, d in enumerate(devs) if (nome_backend, i) not in usados and d['type'] == a['type']]
        alvo = next((i for i in livres if a.get('model') and devs[i]['model'] == a['model']), None)          # o modelo (ids PCI) primeiro
        if alvo is None: alvo = next((i for i in livres if nomes_casam(a.get('name'), devs[i]['name'])), None)
        if alvo is None:
            novo = dispositivo(a['type'], **{k: v for k, v in a.items() if k not in ('type', 'backend', 'all')})
            novo['backends'] = [dict(a['backend'])]; devs.append(novo); usados.add((nome_backend, len(devs) - 1)); continue
        usados.add((nome_backend, alvo)); d = devs[alvo]
        for k in ('vendor', 'name', 'model', 'driver_version', 'firmware_version', 'memory_mb'):
            if d[k] in (None, '') and a.get(k) not in (None, ''): d[k] = a[k]
        for k in ('instructions', 'precisions'): d[k] = _une(d[k], a.get(k) or [])
        if a.get('shared_memory'): d['shared_memory'] = True
        d['identified'] = True
        d['backends'].append(dict(a['backend']))


def dar_dicas(devs, plugins):
    """o acelerador (gpu, npu) sem backend nenhum ganha a dica do que instalar, do primeiro plugin que sabe (a marca mora no plugin)"""
    for d in devs:
        if d['type'] not in ('gpu', 'npu') or d['backends'] or d['hint']: continue
        for _, mod in plugins:
            try: h = mod.dica(d) if hasattr(mod, 'dica') else None
            except Exception: h = None                              # noqa: BLE001 — plugin que quebra não derruba o inventário
            if h: d['hint'] = h; break


def atribuir_ids(devs):
    """id = tipo.número; dentro do tipo, mais memória dedicada primeiro (memória compartilhada conta zero); no empate (duas placas
    iguais), a ordem PCI (raw.pci_slot), e por fim a ordem de entrada. Reordena a lista: cpu, gpu, npu, o resto."""
    def dedicada(d): return 0 if d['shared_memory'] else (d['memory_mb'] or 0)
    def pci(d):
        slot = (d.get('raw') or {}).get('pci_slot')
        return (0, tuple(int(x, 16) for x in re.findall(r'[0-9a-fA-F]+', slot))) if slot else (1, ())
    por_tipo = {}
    for i, d in enumerate(devs): por_tipo.setdefault(d['type'], []).append(((-dedicada(d), pci(d), i), d))
    tipos = [t for t in ORDEM_TIPOS if t in por_tipo] + [t for t in por_tipo if t not in ORDEM_TIPOS]
    devs[:] = []
    for t in tipos:
        for n, (_, d) in enumerate(sorted(por_tipo[t], key=lambda x: x[0])): d['id'] = f'{t}.{n}'; devs.append(d)


# ---------------- privacidade ----------------
def _variantes_pasta(home):
    return {home, home.replace('\\', '/'), home.replace('/', '\\')} if home else set()


def sanitizar(dado, home=None, usuario=None, host=None):
    """a pasta do usuário vira '~'; o nome do usuário vira <user> e o do computador <host> (palavra inteira), em todo texto"""
    home = os.path.expanduser('~') if home is None else home
    usuario = (os.environ.get('USERNAME') or os.environ.get('USER') or '') if usuario is None else usuario
    host = platform.node() if host is None else host
    pastas = sorted((p for p in _variantes_pasta(home) if p), key=len, reverse=True)
    def palavra(nome): return re.compile(r'(?<![A-Za-z0-9])' + re.escape(nome) + r'(?![A-Za-z0-9])', re.I) if nome and len(nome) >= 3 else None
    r_user, r_host = palavra(usuario), palavra(host)

    def limpa(v):
        if isinstance(v, str):
            for p in pastas: v = re.sub(re.escape(p), lambda _: '~', v, flags=re.I)
            if r_user: v = r_user.sub('<user>', v)
            if r_host: v = r_host.sub('<host>', v)
            return v
        if isinstance(v, dict): return {k: limpa(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)): return [limpa(x) for x in v]
        return v
    return limpa(dado)
