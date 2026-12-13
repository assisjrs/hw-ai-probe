"""Roda no Python que tem o OpenVINO: a capacidade de IA medida de um dispositivo dele (CPU, GPU.n, NPU).
  python -I _measure_openvino.py <dispositivo> <segundos>  →  a última linha é um JSON
Computação: alguns FORMATOS (matmul quadrada, matmul de prefill de LLM, convolução 3×3) em fp16 e em int8 (FakeQuantize simétrico,
o padrão que o OpenVINO reconhece como int8), com os dados já no chip (a entrada é um escalar: nada de cópia do host no meio); cada
formato é conferido contra o NumPy pelo máximo e pela soma de cada linha/canal (trazer o resultado inteiro mediria a cópia; a soma
pega o erro espalhado que o máximo não vê); vale o melhor formato que conferiu (cada chip tem o formato dele: uma GPU
integrada medida rendeu ~4× mais em convolução int8 que em matmul 4096). O int8 que estoura na saída em f16 é refeito com a
saída em f32.
Banda: matriz × vetor (lê a matriz inteira a cada inferência, como um LLM gerando texto), conferida contra o NumPy.
Também: o tempo do processo até o primeiro resultado conferido (startup_s), o de compilar (compile_s) e o de liberar (release_s)."""
import time
T0 = time.perf_counter()
import gc, json, sys

import numpy as np
import openvino as ov
from openvino import opset13 as op

FORMATOS = (('matmul 4096', ('mm', 4096, 4096, 4096)), ('matmul 512x4096 (LLM prefill)', ('mm', 512, 4096, 4096)),
            ('conv3x3 512ch 28x28', ('conv', 512, 28)), ('attention 32 heads x 512 x 128 (transformer)', ('attn', 32, 512, 128)))
SO_FP16 = ('attn',)            # a atenção é medida em fp16 (int8 de atenção não é o uso comum)
INT4_K = 16384                 # matriz × vetor com os pesos em int4, como um LLM gera cada token; as linhas saem do tamanho
# a banda: vários tamanhos que a lib escolhe acima do dobro do cache, e vale o melhor (na GPU integrada, o runtime troca de
# caminho com pesos gigantes e a 'banda' cai por software — numa medida, 128 MB → 45 GB/s e 512 MB → 7 GB/s —, então um
# tamanho só não serve)
LIMITE_ATIVACAO = 5.0
TOLERANCIA = {'fp16': 0.02, 'int8': 0.05, 'bandwidth': 0.02}
SAIDA_F32 = {'INFERENCE_PRECISION_HINT': 'f32'}


def _c(v): return op.constant(np.array(v, dtype=np.float32))


def _fq(x, lo, hi, niveis=256): return op.fake_quantize(x, _c(lo), _c(hi), _c(lo), _c(hi), niveis)


def _erro(y, ref):
    y = np.asarray(y, dtype=np.float64).ravel(); ref = np.asarray(ref, dtype=np.float64).ravel()
    if not np.all(np.isfinite(y)): return float('inf')
    return float(np.linalg.norm(y - ref) / max(np.linalg.norm(ref), 1e-12))


def _precisao(cm):
    try: return cm.get_property('INFERENCE_PRECISION_HINT').get_type_name()
    except Exception: return None                                           # noqa: BLE001


CALCULO = ('fullyconnected', 'fully_connected', 'matmul', 'convolution', 'gemm', 'scaled_dot_product_attention',
           'scaleddotproductattention', 'sdpa')   # comparados em minúsculas
PRECISOES_EXECUCAO = {'i8': 'int8', 'u8': 'int8', 'f16': 'fp16', 'f32': 'fp32', 'bf16': 'bf16', 'i4': 'int4', 'u4': 'int4'}


def _execucao(cm):
    """a precisão em que a conta principal (matmul ou convolução) roda de fato, lida no modelo compilado
    (runtimePrecision); None quando o runtime não abre o modelo compilado (a NPU)"""
    try:
        for op in cm.get_runtime_model().get_ordered_ops():
            info = op.get_rt_info()
            if 'layerType' in info and info['layerType'].astype(str).lower() in CALCULO and 'runtimePrecision' in info:
                p = info['runtimePrecision'].astype(str).lower(); return PRECISOES_EXECUCAO.get(p, p)
    except Exception: return None                                           # noqa: BLE001
    return None


def _pesos_int4(cm):
    """os pesos ficaram em int4 no modelo compilado? True (uma constante ou conta em i4/u4, como na CPU), False (as
    constantes aparecem e nenhuma é int4: o runtime desempacotou, a banda não seria de meio byte por peso), None (o runtime não mostra
    as constantes, como a GPU, ou não abre o modelo compilado, como a NPU)"""
    try: ops = list(cm.get_runtime_model().get_ordered_ops())
    except Exception: return None                                           # noqa: BLE001
    constantes = 0
    for o in ops:
        info = o.get_rt_info()
        tipo = info['layerType'].astype(str).lower() if 'layerType' in info else ''
        if 'runtimePrecision' in info and info['runtimePrecision'].astype(str).lower() in ('i4', 'u4'): return True
        constantes += tipo in ('const', 'constant')
    return False if constantes else None


JANELAS = 3                   # o tempo de cada teste em 3 janelas; vale a mediana (ADR-0006)


def _mediana(valores):
    s = sorted(valores); return s[len(s) // 2]


def _janelas(rodada, segundos):
    """execuções por segundo: a mediana de JANELAS janelas que somam 'segundos'; 'rodada' roda um lote e diz quantas execuções fez"""
    taxas = []
    for _ in range(JANELAS):
        n, t0 = 0, time.perf_counter()
        while time.perf_counter() - t0 < segundos / JANELAS or n == 0: n += rodada()
        taxas.append(n / max(time.perf_counter() - t0, 1e-9))
    return _mediana(taxas)


def _vazao(cm, entrada, segundos):
    q = ov.AsyncInferQueue(cm, 0)
    for _ in range(len(q)): q.start_async(entrada)                          # uma rodada de aquecimento fora do relógio
    q.wait_all()
    def rodada():
        for _ in range(len(q)): q.start_async(entrada)
        q.wait_all(); return len(q)
    return _janelas(rodada, segundos)


REPETICOES_LATENCIA = 10


def _latencia_ms(core, modelo, dev, extra, entrada):
    """uma requisição sozinha: o modelo compilado no modo de latência (o de vazão espalha o trabalho de outro jeito), cada inferência
    esperada até o fim; a mediana de REPETICOES_LATENCIA (a primeira, de aquecimento, fica fora)"""
    cm = core.compile_model(modelo, dev, {'PERFORMANCE_HINT': 'LATENCY', **extra}); r = cm.create_infer_request(); r.infer(entrada)
    tempos = []
    for _ in range(REPETICOES_LATENCIA):
        t = time.perf_counter(); r.infer(entrada); tempos.append((time.perf_counter() - t) * 1000)
    del r, cm
    return round(sorted(tempos)[len(tempos) // 2], 3)


def _conv_numpy(a, w):
    """a convolução 3×3 (passo 1, borda 1) pelo NumPy: im2col + matmul"""
    c, h = a.shape[1], a.shape[2]; p = np.pad(a[0], ((0, 0), (1, 1), (1, 1)))
    cols = np.stack([p[:, i:i + h, j:j + h] for i in range(3) for j in range(3)], axis=1).reshape(c * 9, h * h)
    return (w.reshape(w.shape[0], -1) @ cols).reshape(1, w.shape[0], h, h)


def _atencao_numpy(Q, W):
    """softmax(Q·Kᵀ/√d)·V pelo NumPy (K e V empilhados em W)"""
    K, V = W[0], W[1]; s = (Q @ np.swapaxes(K, -1, -2)) / np.sqrt(Q.shape[-1])
    s = np.exp(s - s.max(-1, keepdims=True)); return (s / s.sum(-1, keepdims=True)) @ V


def _formato(rng, forma):
    """(as entradas, a operação do modelo, as operações por inferência, a referência do NumPy, os eixos reduzidos)"""
    if forma[0] == 'mm':
        _, m, k, n = forma
        A = rng.standard_normal((m, k), dtype=np.float32); W = rng.standard_normal((k, n), dtype=np.float32) * 0.05
        return A, W, 2 * m * k * n, (lambda a, w: op.matmul(a, w, False, False)), (lambda A, W: A @ W), [1]
    if forma[0] == 'attn':                                                  # Q = A; K e V empilhados em W
        _, cabecas, seq, dim = forma
        A = rng.standard_normal((1, cabecas, seq, dim), dtype=np.float32) * 0.5
        W = rng.standard_normal((2, 1, cabecas, seq, dim), dtype=np.float32) * 0.5
        def conta(a, w):
            kv = op.split(w, op.constant(np.int64(0)), 2); zero = op.constant(np.array([0], dtype=np.int64))
            return op.scaled_dot_product_attention(a, op.squeeze(kv.output(0), zero), op.squeeze(kv.output(1), zero), causal=False)
        return A, W, 4 * cabecas * seq * seq * dim, conta, _atencao_numpy, [2, 3]
    _, c, h = forma
    A = rng.standard_normal((1, c, h, h), dtype=np.float32); W = rng.standard_normal((c, c, 3, 3), dtype=np.float32) * 0.02
    return A, W, 2 * c * c * 9 * h * h, (lambda a, w: op.convolution(a, w, [1, 1], [1, 1], [1, 1], [1, 1])), _conv_numpy, [2, 3]


def _soma(op_, y, eixos):
    """a soma da conferência, um eixo por vez (do último para o primeiro): na NPU, somar 65.536 elementos num passo só dava
    infinito, embora a conta conferisse; o resultado é a mesma soma"""
    for eixo in sorted(eixos, reverse=True): y = op_.reduce_sum(y, op_.constant(np.array([eixo], dtype=np.int64)), False)
    return y


def _modelo(A, W, conta, eixos, int8):
    x = op.parameter([1], ov.Type.f32, name='x'); a = op.add(op.constant(A), x); w = op.constant(W)
    if int8:
        sa, sw = LIMITE_ATIVACAO / 127, float(np.abs(W).max()) / 127
        a = _fq(a, -128 * sa, 127 * sa); w = _fq(w, -127 * sw, 127 * sw, 255)
    y, e = conta(a, w), op.constant(np.array(eixos, dtype=np.int64))
    return ov.Model([op.reduce_max(y, e, False), _soma(op, y, eixos)], [x], 'ia')


def _computacao(core, dev, rng, segundos, out):
    """o melhor formato conferido de cada precisão; o primeiro fp16 que confere marca o startup, o compile e a precisão"""
    X = np.array([0.0], dtype=np.float32); melhor = {'fp16': None, 'int8': None}; notas = []; out['tests'] = []
    for nome_f, forma in FORMATOS:
        A, W, ops, conta, ref_np, eixos = _formato(rng, forma)
        for prec in (('fp16',) if forma[0] in SO_FP16 else ('fp16', 'int8')):
            int8 = prec == 'int8'
            ref = ref_np(np.clip(A, -128 * LIMITE_ATIVACAO / 127, LIMITE_ATIVACAO) if int8 else A, W)
            ref_max, ref_soma = ref.max(axis=tuple(eixos)), ref.sum(axis=tuple(eixos))
            teste = {'test': nome_f, 'precision': prec, 'runs_as': None, 'throughput_tops': None, 'bandwidth_gb_s': None, 'latency_ms': None, 'error_pct': None,
                     'checked': False}
            out['tests'].append(teste)
            for extra in (({}, SAIDA_F32) if int8 else ({'INFERENCE_PRECISION_HINT': 'f16'},)):
                t = time.perf_counter()
                try: cm = core.compile_model(_modelo(A, W, conta, eixos, int8), dev, {'PERFORMANCE_HINT': 'THROUGHPUT', **extra})
                except Exception as e:                                      # noqa: BLE001
                    notas.append(f'{prec} {nome_f}: could not compile ({str(e).splitlines()[0][:80]})'); continue
                tc = time.perf_counter() - t
                r = cm.create_infer_request().infer({0: X})
                erro = max(_erro(r[0], ref_max), _erro(r[1], ref_soma))
                teste['error_pct'] = round(erro * 100, 3) if np.isfinite(erro) else None
                teste['runs_as'] = _execucao(cm)
                if int8 and teste['runs_as'] not in (None, 'int8'):            # emulado: não é int8, não conta
                    notas.append(f'int8 {nome_f}: emulated in {teste["runs_as"]} (not counted)'); del cm; continue
                if erro > TOLERANCIA[prec]:
                    notas.append(f'{prec} {nome_f}: relative error {erro:.4f} (limit {TOLERANCIA[prec]}), output {_precisao(cm)}')
                    del cm; continue
                if prec == 'fp16' and 'compile_s' not in out:
                    out['compile_s'] = round(tc, 2); out['startup_s'] = round(time.perf_counter() - T0, 2)
                    out['precision'] = teste['runs_as'] or _precisao(cm)       # a de execução; sem ela, a pedida
                tops = round(ops * _vazao(cm, {0: X}, segundos) / 1e12, 2); del cm
                try: lat = _latencia_ms(core, _modelo(A, W, conta, eixos, int8), dev, extra, {0: X})
                except Exception: lat = None                                # noqa: BLE001 — sem o modo de latência: a vazão vale do mesmo jeito
                verificada = '' if teste['runs_as'] else ' (execution precision not reported by the runtime)'
                notas.append(f'{prec} {nome_f}: {tops} TOPS, relative error {erro:.4f}{verificada}')
                teste.update(throughput_tops=tops, latency_ms=lat, checked=True)
                if melhor[prec] is None or tops > melhor[prec][0]: melhor[prec] = (tops, nome_f, teste['runs_as'])
                break
    for prec in ('fp16', 'int8'):
        out['checked'][prec] = melhor[prec] is not None
        if melhor[prec]: out[f'{prec}_tops'] = melhor[prec][0]
    out['int8_runs_as'] = melhor['int8'][2] if melhor['int8'] else None
    out['check'].append('best: ' + ', '.join(f'{p} {m[1]}' for p, m in melhor.items() if m) + ' (checked against NumPy by row/channel '
                        'maxima and sums); ' + '; '.join(notas))


def _banda(core, dev, rng, segundos, tamanhos, out):
    """a banda em cada tamanho (MB, a lib escolhe acima do cache), matriz × vetor conferida contra o NumPy; vale o melhor que conferiu"""
    melhor, notas = None, []
    for mb in tamanhos:
        k = int((mb * 2 ** 20 / 2) ** 0.5)                                  # K² valores fp16 ≈ mb
        nome = f'matrix x vector {mb} MB'
        teste = {'test': nome, 'precision': 'fp16', 'runs_as': None, 'throughput_tops': None, 'bandwidth_gb_s': None, 'latency_ms': None,
                 'error_pct': None, 'checked': False}
        out['tests'].append(teste)
        r = cm = None
        try:
            Wb = rng.standard_normal((k, k), dtype=np.float32) * 0.01
            v = op.parameter([k, 1], ov.Type.f32, name='v')
            cm = core.compile_model(ov.Model([op.matmul(op.constant(Wb), v, False, False)], [v], 'gemv'), dev,
                                    {'PERFORMANCE_HINT': 'LATENCY', 'INFERENCE_PRECISION_HINT': 'f16'})
            teste['runs_as'] = _execucao(cm) or _precisao(cm)
            bytes_ = k * k * (2 if teste['runs_as'] in ('fp16', 'f16', 'bf16') else 4)
            vv = rng.standard_normal((k, 1), dtype=np.float32); r = cm.create_infer_request(); y = r.infer({0: vv})[0]
            erro = _erro(y, Wb @ vv); teste['error_pct'] = round(erro * 100, 3) if np.isfinite(erro) else None
            if erro > TOLERANCIA['bandwidth']: notas.append(f'{nome}: relative error {erro:.4f}'); continue
            gb_s = round(bytes_ * _janelas(lambda: (r.infer({0: vv}), 1)[1], segundos) / 1e9, 1)   # só o que conferiu é cronometrado
            teste.update(bandwidth_gb_s=gb_s, checked=True); notas.append(f'{nome}: {gb_s} GB/s, relative error {erro:.4f}')
            if melhor is None or gb_s > melhor[0]: melhor = (gb_s, nome)
        except Exception as e:                                              # noqa: BLE001
            notas.append(f'{nome}: failed ({str(e).splitlines()[0][:100]})')
        finally:                                                            # libera também o tamanho que falhou no meio
            t = time.perf_counter(); r = cm = None; gc.collect()
            out['release_s'] = round(time.perf_counter() - t, 3)
    out['checked']['bandwidth'] = melhor is not None
    if melhor: out['memory_bandwidth_gb_s'] = melhor[0]
    out['check'].append('bandwidth best: ' + (melhor[1] if melhor else 'none') + ' (sizes above twice the cache); ' + '; '.join(notas))


def _int4(core, dev, rng, segundos, out, mb):
    """a geração de um LLM com pesos int4 (matriz × vetor; o padrão de compressão de pesos que o OpenVINO reconhece: constante
    i4 → convert → × escala por canal); mede os GB/s dos pesos comprimidos e os TOPS; conferida contra o NumPy. Fora do score"""
    k = INT4_K; n = max(1, int(mb * 2 ** 20 * 2 / k))                    # pesos int4 = mb (o menor tamanho acima do dobro do cache)
    nome = f'int4 LLM decode {k}x{n} ({mb} MB of weights)'
    t = {'test': nome, 'precision': 'int4', 'runs_as': None, 'throughput_tops': None, 'bandwidth_gb_s': None, 'latency_ms': None,
         'error_pct': None, 'checked': False}; out['tests'].append(t)
    cm = r = None
    try:
        Wq = rng.integers(-8, 8, size=(n, k), dtype=np.int8)                # os inteiros direto (sem a matriz float: menos RAM)
        escala = (rng.random((n, 1), dtype=np.float32) * 0.01 + 0.001)
        emp = ((Wq[:, 0::2] & 0x0F) | ((Wq[:, 1::2] & 0x0F) << 4)).astype(np.uint8)
        w = op.multiply(op.convert(op.constant(ov.Tensor(emp, [n, k], ov.Type.i4)), ov.Type.f16), op.constant(escala.astype(np.float16)))
        v = op.parameter([1, k], ov.Type.f32, name='v')
        cm = core.compile_model(ov.Model([op.matmul(v, op.convert(w, ov.Type.f32), False, True)], [v]), dev,
                                {'PERFORMANCE_HINT': 'LATENCY', 'INFERENCE_PRECISION_HINT': 'f16'})
        pesos = _pesos_int4(cm)
        if pesos is False: out['check'].append(f'{nome}: weights unpacked by the runtime (not counted)'); return
        t['runs_as'] = 'int4' if pesos else None                            # a precisão dos pesos; None: o runtime não mostra
        if pesos is None: out['check'].append(f'{nome}: this runtime does not show the weights format')
        vv = rng.standard_normal((1, k), dtype=np.float32); r = cm.create_infer_request(); y = r.infer({0: vv})[0]
        erro = _erro(y, vv @ (Wq.astype(np.float32) * escala).T); t['error_pct'] = round(erro * 100, 3) if np.isfinite(erro) else None
        if erro > TOLERANCIA['fp16']: out['check'].append(f'{nome}: relative error {erro:.4f}'); return
        taxa = _janelas(lambda: (r.infer({0: vv}), 1)[1], segundos)
        t.update(bandwidth_gb_s=round(n * k / 2 * taxa / 1e9, 1), throughput_tops=round(2 * n * k * taxa / 1e12, 3), checked=True)
        out['check'].append(f'{nome}: {t["bandwidth_gb_s"]} GB/s of int4 weights, relative error {erro:.4f}')
    except Exception as e:                                                  # noqa: BLE001 — runtime ou chip sem int4
        out['check'].append(f'{nome}: not available ({str(e).splitlines()[0][:100]})')
    finally: cm = r = None; gc.collect()                                    # libera também quando falha no meio


def main(dev, segundos, tamanhos=(128,)):
    core = ov.Core(); rng = np.random.default_rng(0); out = {'checked': {}, 'check': []}
    _computacao(core, dev, rng, segundos, out)
    _int4(core, dev, rng, segundos, out, min(tamanhos))
    _banda(core, dev, rng, segundos, tamanhos, out)
    out.update(transfer_gb_s=None, memory_released=None)                    # o OpenVINO não diz a memória do chip
    out['check'] = '; '.join(out['check'])
    return out


if __name__ == '__main__':
    tamanhos = [int(x) for x in sys.argv[3].split(',')] if len(sys.argv) > 3 else [128]
    try: print(json.dumps(main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 2.0, tamanhos)))
    except Exception as e: print(json.dumps({'problem': f'the OpenVINO measurement failed: {str(e).splitlines()[0][:200]}'}))  # noqa: BLE001
