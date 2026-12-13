"""A capacidade de IA de cada chip: um score para a máquina e para cada chip, e os TOPS de IA.
Só hardware: operações sintéticas, nenhum modelo nem tarefa.
  declarada  o que o chip promete: o catálogo do runtime ou a conta pelo driver (o plugin diz qual), ou a conta pelas
             instruções da CPU (núcleos × clock × operações por ciclo); a banda da RAM pelos módulos
  medida     multiplicação de matrizes em int8 e fp16 (computação) e matriz × vetor (a banda: o gargalo de um LLM gerando texto), no
             runtime do próprio chip (plugin com medir_ia), cada uma conferida contra a CPU; a que não confere não conta
  score      do chip: média geométrica de computação, banda e capacidade, cada uma dividida pela REFERENCIA (que vale 1000) — fixa e
             sem teto, para máquinas antigas (abaixo de 1000) e futuras (acima); da máquina: o melhor chip e a soma dos chips
Sem estado: nada é gravado aqui."""
import math, time

from hw_ai_probe.inventario import backends as _backends
from hw_ai_probe import energia

# a referência do score (o chip que vale 1000 pontos); mudar estes números muda todos os scores: é uma nova versão do contrato
REFERENCIA = {'compute_tops': 10.0, 'memory_bandwidth_gb_s': 100.0, 'memory_mb': 8192, 'score': 1000}   # ADR-0008


def eixo_memoria(mb):
    """o eixo da memória no score: até a referência, linear; acima, 1 ponto a cada vez
    que dobra (8 GB = 1, 16 = 2, 32 = 3, 64 = 4, 128 = 5). Mais memória sempre soma (cabe modelo maior), mas não domina: a CPU com
    128 GB não passa uma placa muito mais rápida só pela quantidade"""
    r = mb / REFERENCIA['memory_mb']
    return r if r <= 1 else 1 + math.log2(r)
TIPOS_IA = ('cpu', 'gpu', 'npu')
SEGUNDOS_POR_MEDIDA = 2.0
BYTES_POR_CANAL = 8                 # cada módulo de RAM listado, um canal de 64 bits
FRACAO_COMPARTILHADA = 0.5          # integrada e NPU: o Windows dá a elas até a metade da RAM

# operações por ciclo por núcleo de CPU, pelo melhor conjunto de instruções que ele tem (densas; int8 = multiplicar e somar)
OPS_CPU_INT8 = (('amx_int8', 2048), ('avx512_vnni', 256), ('avx_vnni', 128), ('avx2', 64), ('dotprod', 64), ('sse2', 16), ('neon', 16))
OPS_CPU_FP32 = (('avx512f', 64), ('fma', 32), ('avx', 16), ('neon', 16), ('sse', 8))
OPS_CPU_FP16 = (('amx_bf16', 1024), ('avx512_fp16', 128))     # sem elas, o fp16 da CPU roda como fp32
FATOR_NUCLEO_EFICIENTE = 0.5        # o núcleo eficiente tem metade da largura vetorial do de desempenho (ADR-0009)


def _melhor(instrucoes, tabela):
    return next((ops for nome, ops in tabela if nome in instrucoes), None)


def cpu_declarada(d):
    """a conta da CPU: núcleos físicos × clock base × operações por ciclo do melhor conjunto de instruções (estimativa densa)"""
    raw, inst = d.get('raw') or {}, set(d.get('instructions') or [])
    nucleos, mhz = raw.get('core_count'), raw.get('base_clock_mhz')
    if raw.get('performance_core_count') and raw.get('efficient_core_count'):          # CPU híbrida: o eficiente vale meio
        nucleos = raw['performance_core_count'] + raw['efficient_core_count'] * FATOR_NUCLEO_EFICIENTE
    if not nucleos or not mhz: return {'declared_int8_tops': None, 'declared_fp16_tops': None}
    por_ciclo = nucleos * mhz * 1e6 / 1e12
    i8, f32 = _melhor(inst, OPS_CPU_INT8), _melhor(inst, OPS_CPU_FP32)
    f16 = max(x for x in (_melhor(inst, OPS_CPU_FP16), f32) if x) if (f32 or _melhor(inst, OPS_CPU_FP16)) else None
    return {'declared_int8_tops': round(por_ciclo * i8, 2) if i8 else None, 'declared_fp16_tops': round(por_ciclo * f16, 2) if f16 else None}


def banda_da_ram(memoria):
    """a banda teórica da RAM: a velocidade de cada módulo (MT/s) × 8 bytes, somada (cada módulo listado é um canal)"""
    mods = [m for m in (memoria or {}).get('modules') or [] if m.get('speed_mhz')]
    return round(sum(m['speed_mhz'] * 1e6 * BYTES_POR_CANAL for m in mods) / 1e9, 1) if mods else None


def _memoria_ia(d, ram_mb):
    """a memória que o chip usa para IA: a dedicada (placa discreta), a RAM (CPU) ou a parte da RAM que o sistema dá (integrada, NPU)"""
    if d['type'] == 'cpu': return ram_mb
    if usa_ram(d):
        parte = int(ram_mb * FRACAO_COMPARTILHADA) if ram_mb else None
        return max(x for x in (d.get('memory_mb'), parte) if x) if (d.get('memory_mb') or parte) else None
    return d['memory_mb']


TAMANHOS_BANDA_MB = (64, 128, 256, 512)   # ADR-0007
# a expectativa de tokens/s de um LLM: gerar cada token lê todos os pesos uma vez — tokens/s ≈ banda ÷ pesos.
# Tamanhos por número de parâmetros (bilhões), sem nome de modelo; int4 = meio byte por parâmetro, mais 10% (escalas, embeddings)
TAMANHOS_LLM_BILHOES = (3, 7, 14, 32, 70)   # ADR-0010
BYTES_POR_PARAMETRO_INT4 = 0.5
SOBRA_PESOS = 1.1
FOLGA_MEMORIA_MB = 1024            # o contexto (KV), as ativações e o runtime: sem essa folga o modelo não roda (ADR-0010)


def tokens_llm(banda_gb_s, memoria_mb):
    """{'llm_<N>b_int4_tok_s': teto de tokens/s} para cada tamanho: banda ÷ tamanho dos pesos em int4 (uma pessoa por vez, o modelo
    inteiro na memória do chip; os programas chegam a ~60–85% disso; o prefill não entra). Não cabe na memória (com a folga de
    FOLGA_MEMORIA_MB) ou sem banda: None"""
    out = {}
    for b in TAMANHOS_LLM_BILHOES:
        gb = b * BYTES_POR_PARAMETRO_INT4 * SOBRA_PESOS
        cabe = banda_gb_s and memoria_mb and gb * 1024 + FOLGA_MEMORIA_MB <= memoria_mb
        out[f'llm_{b}b_int4_tok_s'] = round(banda_gb_s / gb, 1) if cabe else None
    return out


def tamanhos_banda(cache_mb):
    """os tamanhos (MB) da matriz da banda (vários tamanhos, vale o melhor): só os que têm pelo menos o dobro do maior
    cache conhecido (senão o melhor caso mediria o cache, não a memória); se o cache passar de todos, uma potência de 2 acima dele"""
    piso = 2 * cache_mb if cache_mb else 0
    acima = [t for t in TAMANHOS_BANDA_MB if t >= piso]
    return acima or [2 ** math.ceil(math.log2(piso))]


def _alvo(b): return b.get('index') if 'index' in b else b.get('device')


def _do_plugin(d, entradas):
    """a entrada de um plugin que fala do dispositivo (pelo backend e o índice ou o nome do dispositivo nele)"""
    chaves = [(b['name'], _alvo(b)) for b in d.get('backends') or []]
    return next((e for k in chaves for e in entradas if (e['backend'], e.get('index', e.get('device'))) == k), None)


def capacidades_dos_plugins(ctx=None):
    out = []
    for _, mod in _backends.descobrir():
        if not hasattr(mod, 'capacidade'): continue
        try: out.extend(mod.capacidade(ctx) or [])
        except Exception: continue                                  # noqa: BLE001 — plugin que quebra não derruba a leitura
    return out


def declarada(inv, plugins=None, ctx=None):
    """uma linha por CPU, GPU e NPU: os TOPS e a banda declarados, a fonte e a memória para IA"""
    entradas = (plugins or (lambda: capacidades_dos_plugins(ctx)))()
    ram = (inv.get('memory') or {}).get('memory_mb'); banda_ram = banda_da_ram(inv.get('memory'))
    out = []
    for d in inv.get('devices') or []:
        if d['type'] not in TIPOS_IA: continue
        e = _do_plugin(d, entradas) or {}
        if d['type'] == 'cpu':
            e = {**cpu_declarada(d), 'declared_source': 'estimate: physical cores × base clock × operations per cycle of its instruction sets'}
        banda = e.get('declared_memory_bandwidth_gb_s') or (banda_ram if d['type'] == 'cpu' or d.get('shared_memory') or d['type'] == 'npu' else None)
        out.append({'device': d['id'], 'name': d.get('name'), 'declared_int8_tops': e.get('declared_int8_tops'),
                    'declared_fp16_tops': e.get('declared_fp16_tops'), 'declared_memory_bandwidth_gb_s': banda,
                    'declared_source': e.get('declared_source'), 'memory_mb': _memoria_ia(d, ram)})
    return out


def score_chip(r):
    """1000 × raiz cúbica de (computação/ref × banda/ref × eixo_memoria); a computação é a média geométrica do int8 e do fp16 que
    conferiram (só um: ele). Sem computação, banda ou memória medidas: None (não se inventa)"""
    tops = [x for x in (r.get('int8_tops'), r.get('fp16_tops')) if x]
    if not tops or not r.get('memory_bandwidth_gb_s') or not r.get('memory_mb'): return None
    comp = math.prod(tops) ** (1 / len(tops))
    eixos = (comp / REFERENCIA['compute_tops'], r['memory_bandwidth_gb_s'] / REFERENCIA['memory_bandwidth_gb_s'],
             eixo_memoria(r['memory_mb']))
    return round(REFERENCIA['score'] * math.prod(eixos) ** (1 / 3))


def usa_ram(d):
    """o chip usa a RAM do sistema: GPU integrada ou um chip que não diz a própria memória (o mesmo critério do eixo de memória)"""
    return bool(d.get('shared_memory') or not d.get('memory_mb'))


def dominios_de_memoria(inv):
    """{dispositivo: domínio de memória}: CPU, GPU integrada e NPU dividem a RAM ('ram'); cada placa dedicada é o próprio domínio"""
    return {d['id']: ('ram' if d['type'] in ('cpu', 'npu') or usa_ram(d) else d['id'])
            for d in inv.get('devices') or [] if d['type'] in TIPOS_IA}


def score_maquina(linhas, dominios=None):
    """o melhor chip (o que uma tarefa sozinha alcança) e a soma do que a máquina aguenta em paralelo: por domínio de memória, o
    melhor chip de cada um (CPU, GPU integrada e NPU dividem a RAM e o barramento: somá-los contaria a memória várias vezes; ADR-0008).
    Sem os domínios, cada chip é o próprio domínio. Os TOPS somados continuam somando todos: a computação roda em paralelo"""
    def soma(chave):
        vals = [x[chave] for x in linhas if x.get(chave)]
        return round(sum(vals), 2) if vals else None
    totais = {'total_int8_tops': soma('int8_tops'), 'total_fp16_tops': soma('fp16_tops'),           # os TOPS da máquina
              'declared_total_int8_tops': soma('declared_int8_tops'), 'declared_total_fp16_tops': soma('declared_fp16_tops')}
    com = [x for x in linhas if x.get('score') is not None]
    if not com: return {'best_score': None, 'best_device': None, 'total_score': None, **totais}
    melhor = max(com, key=lambda x: x['score'])
    por_dominio = {}
    for x in com:
        k = (dominios or {}).get(x['device'], x['device'])
        por_dominio[k] = max(por_dominio.get(k, 0), x['score'])
    return {'best_score': melhor['score'], 'best_device': melhor['device'], 'total_score': sum(por_dominio.values()), **totais}


def medidores_dos_plugins():
    return {nome: mod.medir_ia for nome, mod in _backends.descobrir() if hasattr(mod, 'medir_ia')}


MEDIDAS = ('int8_tops', 'fp16_tops', 'memory_bandwidth_gb_s')
CONFERENCIA_DE = {'int8_tops': 'int8', 'fp16_tops': 'fp16', 'memory_bandwidth_gb_s': 'bandwidth'}
EXTRAS = ('transfer_gb_s', 'compile_s', 'startup_s', 'release_s', 'memory_released', 'fp16_runs_as', 'int8_runs_as')
GRAFIA_PRECISAO = {'f16': 'fp16', 'f32': 'fp32', 'bf16': 'bf16', 'fp16': 'fp16', 'fp32': 'fp32', 'i8': 'int8', 'u8': 'int8', 'int8': 'int8'}   # a do runtime → a dos testes
VAZIA = {**{k: None for k in MEDIDAS + EXTRAS}, 'backend': None, **{f'llm_{b}b_int4_tok_s': None for b in TAMANHOS_LLM_BILHOES}}
CAMPOS_TESTE = ('test', 'precision', 'runs_as', 'throughput_tops', 'bandwidth_gb_s', 'latency_ms', 'error_pct', 'checked')


def _medir_todos(d, ctx, medidores, segundos):
    """a placa que roda por mais de um runtime é medida por todos: cada runtime do chip que sabe medir, na ordem dos backends"""
    out = []
    for b in d.get('backends') or []:
        f = medidores.get(b['name'])
        if f and b['name'] not in {x[0] for x in out}:
            m = f(ctx, _alvo(b), segundos)
            if m: out.append((b['name'], m))
    return out


def _do_runtime(base, backend, m):
    """a linha do chip com o que um runtime mediu (o que não conferiu não conta)"""
    linha = {**base, 'backend': backend}
    if m.get('problem'): return {**linha, 'problem': m['problem'], 'hint': m.get('hint')}
    ok = m.get('checked') or {}
    linha.update({k: m.get(k) for k in EXTRAS}, check=m.get('check'))
    linha['fp16_runs_as'] = GRAFIA_PRECISAO.get(m.get('precision'), m.get('precision'))     # a mesma grafia dos testes
    linha['int8_runs_as'] = GRAFIA_PRECISAO.get(m.get('int8_runs_as'), m.get('int8_runs_as'))
    if linha['int8_runs_as'] not in (None, 'int8'):                     # o int8 emulado em fp16/fp32 não conta
        ok = {**ok, 'int8': False}
        linha['check'] = '; '.join(x for x in (linha.get('check'), f"int8: emulated in {linha['int8_runs_as']} (not counted)") if x)
    for k in MEDIDAS: linha[k] = m.get(k) if ok.get(CONFERENCIA_DE[k]) else None
    linha['checked'] = all(ok.get(CONFERENCIA_DE[k]) for k in MEDIDAS)    # o teste que não rodou também reprova
    linha['score'] = score_chip(linha)
    return linha


def medir(inv, ctx=None, dispositivos=None, medidores=None, declarada_de=None, segundos=SEGUNDOS_POR_MEDIDA, fonte_energia=None):
    """mede cada chip por todos os runtimes dele que sabem medir e fica com o resultado inteiramente conferido (o parcial perde, mesmo
    de score maior; depois, o maior score); junta a declarada e o score"""
    t0 = time.perf_counter()
    medidores = medidores if medidores is not None else medidores_dos_plugins()
    decl = {x['device']: x for x in (declarada_de or (lambda i: declarada(i, ctx=ctx)))(inv)}
    ram = (inv.get('memory') or {}).get('memory_mb')
    linhas, testes = [], []
    for d in inv.get('devices') or []:
        if d['type'] not in TIPOS_IA or (dispositivos and d['id'] not in dispositivos): continue
        base = decl.get(d['id']) or {'device': d['id'], 'name': d.get('name'), 'declared_int8_tops': None, 'declared_fp16_tops': None,
                                     'declared_memory_bandwidth_gb_s': None, 'declared_source': None, 'memory_mb': _memoria_ia(d, ram)}
        vazia = {**base, **VAZIA, 'score': None, 'checked': False, 'check': None, 'problem': None, 'hint': None}
        medidas = _medir_todos(d, ctx, medidores, segundos)
        if not medidas:
            linhas.append({**vazia, 'problem': 'no AI runtime that can measure this device', 'hint': d.get('hint') or
                           'install an AI runtime for this device and point the library to its Python (see the hint of: hw-ai-probe get devices)'})
            continue
        candidatas = [_do_runtime(vazia, b, m) for b, m in medidas]
        # o runtime todo conferido ganha do parcial, mesmo de score maior; depois, o maior score
        escolhida = max(candidatas, key=lambda x: (x['checked'], x['score'] is not None, x['score'] or 0))
        outros = [f"{x['backend']}: {x['problem']}" for x in candidatas if x is not escolhida and x.get('problem')]
        if outros: escolhida['check'] = '; '.join([*([escolhida['check']] if escolhida.get('check') else []), *outros])
        bandas = [escolhida.get('memory_bandwidth_gb_s')] + [t.get('bandwidth_gb_s') for b, m in medidas if b == escolhida['backend']
                                                             for t in m.get('tests') or [] if t.get('checked') and t.get('bandwidth_gb_s')]
        escolhida.update(tokens_llm(max((x for x in bandas if x), default=None), escolhida.get('memory_mb')))
        linhas.append(escolhida)
        testes += [{'device': d['id'], 'backend': b, **{k: t.get(k) for k in CAMPOS_TESTE}} for b, m in medidas for t in m.get('tests') or []]
    medidas = [x for x in linhas if x['backend']]
    return {'benchmark': 'ai', 'reference': dict(REFERENCIA), 'devices': linhas, 'tests': testes, 'machine': score_maquina(linhas, dominios_de_memoria(inv)),
            'elapsed_s': round(time.perf_counter() - t0, 1), 'power_source': (fonte_energia or energia.fonte)(), 'checked': bool(medidas) and all(x['checked'] for x in medidas)}
