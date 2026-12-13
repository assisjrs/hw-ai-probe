"""CUDA: pergunta ao nvidia-smi (sem ele, o plugin some). Dá nome, memória, driver e capacidade de computação; dela saem as precisões."""
import os, subprocess

NOME = 'cuda'
CAMPOS = 'index,name,memory.total,driver_version,compute_cap'
PRECISAO_MINIMA = {'fp16': (5, 3), 'int8': (6, 1), 'bf16': (8, 0), 'fp8': (8, 9)}
ORDEM_PRECISOES = ('fp32', 'fp16', 'bf16', 'int8', 'fp8')


def _capacidade(texto):
    try: a, b = texto.strip().split('.'); return int(a), int(b)
    except (ValueError, AttributeError): return None


def _precisoes(cap):
    ok = {'fp32'} | ({p for p, minimo in PRECISAO_MINIMA.items() if cap >= minimo} if cap else set())
    return [p for p in ORDEM_PRECISOES if p in ok]


def _consulta(ctx, exe, campos):
    return ctx.roda([exe, f'--query-gpu={campos}', '--format=csv,noheader,nounits'], 30)


def dica(d):
    """a GPU NVIDIA sem backend: falta o driver (é ele que traz o nvidia-smi)"""
    return 'install the NVIDIA driver (it brings nvidia-smi)' if d['type'] == 'gpu' and 'nvidia' in (d.get('vendor') or '').lower() else None


def detectar(ctx):
    exe = ctx.achar('nvidia-smi')
    if not exe: return None
    saida, com_cap = _consulta(ctx, exe, CAMPOS), True
    if not saida: saida, com_cap = _consulta(ctx, exe, CAMPOS.rsplit(',', 1)[0]), False         # drivers antigos não têm compute_cap
    out = []
    for linha in (saida or '').splitlines():
        p = [x.strip() for x in linha.split(',')]
        try: indice, memoria = int(p[0]), int(float(p[2]))
        except (ValueError, IndexError): continue
        if len(p) < 4: continue
        cap = _capacidade(p[4]) if com_cap and len(p) > 4 else None
        out.append({'type': 'gpu', 'name': p[1], 'vendor': 'NVIDIA', 'memory_mb': memoria, 'driver_version': p[3],
                    'instructions': [f'sm_{cap[0]}{cap[1]}'] if cap else [], 'precisions': _precisoes(cap),
                    'backend': {'name': 'cuda', 'index': indice}})
    return out or None


# o uso ao vivo; o núcleo pergunta por hw_ai_probe.gpu_usage
def _num(s):
    try: return int(float(s))
    except ValueError: return None           # '[N/A]' no Windows WDDM: sem memória por processo

def _smi(consulta):
    """as linhas do nvidia-smi para uma consulta ao vivo (--query-gpu=… ou --query-compute-apps=…), já separadas; sem ele, []"""
    try: saida = subprocess.run(['nvidia-smi', consulta, '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError): return []
    return [[x.strip() for x in l.split(',')] for l in (saida or '').strip().splitlines()]


def uso_dispositivos():
    """o uso agora de cada placa NVIDIA, pelo índice do CUDA (para o get usage fora do Windows):
    [{'backend': 'cuda', 'index', 'name', 'utilization_pct', 'memory_used_mb', 'memory_mb', 'temperature_c', 'clock_mhz'}]; sem nvidia-smi, []"""
    out = []
    for c in _smi('--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,clocks.gr'):
        if len(c) >= 7 and c[0].isdigit():
            pct = _num(c[2])
            out.append({'backend': 'cuda', 'index': int(c[0]), 'name': c[1], 'utilization_pct': float(pct) if pct is not None else None,
                        'memory_used_mb': _num(c[3]), 'memory_mb': _num(c[4]), 'temperature_c': _num(c[5]), 'clock_mhz': _num(c[6])})
    return out


def uso():
    """a GPU NVIDIA agora, pelo nvidia-smi (para hw_ai_probe.gpu_usage): {'processes': [{'pid', 'memory_used_mb' (None no Windows WDDM), 'name'}], 'memory_used_mb', 'memory_mb',
    'utilization_pct' (o % de uso do motor de cálculo)};
    sem nvidia-smi, a placa vazia. Sem cache nem arquivo: quem compartilha a leitura entre processos é o programa que usa a lib."""
    v = {'processes': [], 'memory_used_mb': 0, 'memory_mb': 0, 'utilization_pct': 0}
    for c in _smi('--query-compute-apps=pid,used_memory,process_name'):
        if len(c) >= 2 and c[0].isdigit(): v['processes'].append({'pid': int(c[0]), 'memory_used_mb': _num(c[1]), 'name': os.path.basename(c[2]) if len(c) > 2 else '?'})
    g = _smi('--query-gpu=memory.used,memory.total,utilization.gpu')
    if g: v['memory_used_mb'], v['memory_mb'], v['utilization_pct'] = ([_num(x) or 0 for x in g[0]] + [0, 0, 0])[:3]
    return v


# ---------------- a capacidade de IA (declarada pelo driver, sem dependência; medida pelo PyTorch, se houver) ----------------
# operações densas por ciclo por SM, por arquitetura (compute capability): (int8, fp16 nos tensor cores; sem eles, a taxa dos núcleos)
# a 6.1 (Pascal de consumo) faz fp16 nativo a 1/64 do fp32 (4 por ciclo por SM; o PyTorch em half usa essa taxa);
# a 10.0 (Blackwell de datacenter, B200: ~2,25 PFLOPS fp16 densos em 148 SMs) também está na tabela
TAXA_POR_SM = {(6, 0): (None, 256), (6, 1): (1024, 4), (7, 0): (512, 1024), (7, 2): (512, 1024), (7, 5): (2048, 1024),
               (8, 0): (4096, 2048), (8, 6): (2048, 1024), (8, 7): (2048, 1024), (8, 9): (2048, 1024), (9, 0): (8192, 4096),
               (10, 0): (16384, 8192), (12, 0): (2048, 1024)}
ATRIBUTOS = {'sm': 16, 'clock_khz': 13, 'memoria_khz': 36, 'barramento_bits': 37, 'cc_maior': 75, 'cc_menor': 76,
             'pci_dominio': 50, 'pci_barramento': 33, 'pci_dispositivo': 34}
TEMPO_MEDIR_S = 600
SONDA_TORCH = 'import json, torch; print(json.dumps({"cuda": torch.cuda.is_available()}))'


def _atributos_do_driver():
    """{índice: {atributo: valor}} pela API do driver (nvcuda.dll / libcuda.so.1, que vêm com o driver); sem driver, {}"""
    import ctypes
    try: lib = ctypes.WinDLL('nvcuda.dll') if os.name == 'nt' else ctypes.CDLL('libcuda.so.1')
    except OSError: return {}
    I, PI = ctypes.c_int, ctypes.POINTER(ctypes.c_int)                             # as assinaturas da API do driver
    for nome, args in (('cuInit', [ctypes.c_uint]), ('cuDeviceGetCount', [PI]), ('cuDeviceGet', [PI, I]), ('cuDeviceGetAttribute', [PI, I, I])):
        f = getattr(lib, nome); f.argtypes = args; f.restype = I
    if lib.cuInit(0) != 0: return {}
    n = ctypes.c_int(); lib.cuDeviceGetCount(ctypes.byref(n)); out = {}
    for i in range(n.value):
        dev = ctypes.c_int()
        if lib.cuDeviceGet(ctypes.byref(dev), i) != 0: continue
        out[i] = {}
        for k in ATRIBUTOS.values():
            v = ctypes.c_int()
            if lib.cuDeviceGetAttribute(ctypes.byref(v), k, dev) == 0: out[i][k] = v.value
    return out


def capacidade(ctx, atributos=None):
    """os TOPS densos declarados (SMs × clock × a taxa por SM da arquitetura) e a banda (2 × clock da memória × barramento)"""
    out = []
    lidos = (atributos or _atributos_do_driver)() or {}
    # o driver numera a placa mais rápida primeiro; o nvidia-smi (o índice do inventário) numera pela ordem PCI
    pci = lambda par: tuple(par[1].get(ATRIBUTOS[k], -1) for k in ('pci_dominio', 'pci_barramento', 'pci_dispositivo')) + (par[0],)
    for i, (_, a) in enumerate(sorted(lidos.items(), key=pci)):
        cc = (a.get(ATRIBUTOS['cc_maior']), a.get(ATRIBUTOS['cc_menor'])); taxa = TAXA_POR_SM.get(cc)
        ciclos = (a.get(ATRIBUTOS['sm']) or 0) * (a.get(ATRIBUTOS['clock_khz']) or 0) * 1e3 / 1e12
        mem, bus = a.get(ATRIBUTOS['memoria_khz']), a.get(ATRIBUTOS['barramento_bits'])
        out.append({'backend': NOME, 'index': i,
                    'declared_int8_tops': round(ciclos * taxa[0], 1) if taxa and taxa[0] and ciclos else None,
                    'declared_fp16_tops': round(ciclos * taxa[1], 1) if taxa and ciclos else None,
                    'declared_memory_bandwidth_gb_s': round(2 * mem * 1e3 * bus / 8 / 1e9, 1) if mem and bus else None,
                    'declared_source': f'driver: SM count × clock × the per-SM dense rate of compute capability {cc[0]}.{cc[1]}'})
    return out


def medir_ia(ctx, alvo, segundos):
    """mede a placa no Python que tem o PyTorch com CUDA (_measure_cuda.py); sem ele, None (outro backend tenta, ou a linha diz o que fazer)"""
    py = ctx.python_de(NOME, 'torch', aceita=(SONDA_TORCH, lambda d: bool(d.get('cuda'))))
    if not py: return None
    import json
    script = os.path.join(os.path.dirname(__file__), '_measure_cuda.py')
    from hw_ai_probe import ai
    tamanhos = ','.join(str(t) for t in ai.TAMANHOS_BANDA_MB)   # a lista inteira: a placa filtra pelo L2 dela, não pelo cache da CPU
    saida = ctx.roda([py, '-I', script, str(alvo), str(segundos), tamanhos], TEMPO_MEDIR_S)   # -I: sem a pasta dos plugins no caminho
    try: return json.loads((saida or '').strip().splitlines()[-1])
    except (ValueError, IndexError): return {'problem': 'the CUDA measurement gave no answer (timeout or crash)', 'hint': 'run it again; '
                                             'if it repeats, check the driver and the PyTorch build (torch.cuda.is_available())'}
