"""Roda no Python que tem o PyTorch com CUDA: a capacidade de IA medida de uma placa NVIDIA.
  python -I _measure_cuda.py <índice> <segundos>  →  a última linha é um JSON
Computação: alguns FORMATOS (matmul quadrada, matmul de prefill de LLM, convolução 3×3) em fp16 e, nas matmuls, em int8
(torch._int_mm, acumulação em int32); cada um conferido contra a CPU (fp16: erro relativo de linhas ou de uma imagem do lote; int8:
exato); vale o melhor formato que conferiu. Banda: matriz × vetor em fp16 (lê a matriz inteira, como um LLM gerando texto).
Transferência: cópia da RAM (memória fixada) para a placa. Também: o tempo até o primeiro resultado conferido (startup_s), o de
liberar (release_s) e se a memória voltou ao nível de antes."""
import contextlib, time
T0 = time.perf_counter()
import json, math, os, sys

os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'    # o índice é o do nvidia-smi (ordem PCI), não o 'mais rápido primeiro' do CUDA
import torch
import torch.nn.functional as F

FORMATOS = (('matmul 4096', ('mm', 4096, 4096, 4096)), ('matmul 512x8192 (LLM prefill)', ('mm', 512, 8192, 8192)),
            ('matmul 8192', ('mm', 8192, 8192, 8192)), ('conv3x3 512ch 28x28 batch 8', ('conv', 512, 28, 8)),
            ('attention 32 heads x 512 x 128 batch 8 (transformer)', ('attn', 32, 512, 128, 8)))
TRANSFERENCIA_MB = 512
FOLGA_LIBERADA_MB = 64      # a memória volta ao nível de antes, com esta folga
AMOSTRAS = 24                 # linhas conferidas espalhadas do começo ao fim, não só as primeiras


def _linhas(n):
    """AMOSTRAS índices de 0 a n-1, espalhados (o começo, o meio e o fim entram)"""
    return sorted({round(i * (n - 1) / (AMOSTRAS - 1)) for i in range(AMOSTRAS)})
TOLERANCIA = {'fp16': 0.01, 'bandwidth': 0.01}


JANELAS = 3                   # o tempo de cada teste em 3 janelas; vale a mediana (ADR-0006)


def _mediana(valores):
    s = sorted(valores); return s[len(s) // 2]


def _vazao(f, segundos, janelas_=JANELAS):
    """execuções por segundo: a mediana de 'janelas_' janelas que somam 'segundos' (cada execução esperada pelo synchronize)"""
    f(); torch.cuda.synchronize(); taxas = []
    for _ in range(janelas_):
        n, t0 = 0, time.perf_counter()
        while time.perf_counter() - t0 < segundos / janelas_ or n == 0:
            for _ in range(5): f()
            torch.cuda.synchronize(); n += 5
        taxas.append(n / max(time.perf_counter() - t0, 1e-9))
    return _mediana(taxas)


REPETICOES_LATENCIA = 10


def _latencia_ms(f):
    """uma requisição sozinha: cada execução esperada até o fim (sincronizada); a mediana de REPETICOES_LATENCIA"""
    tempos = []
    for _ in range(REPETICOES_LATENCIA):
        t = time.perf_counter(); f(); torch.cuda.synchronize(); tempos.append((time.perf_counter() - t) * 1000)
    return round(sorted(tempos)[len(tempos) // 2], 3)


def _erro(a, b): return float((a.float() - b.float()).norm() / max(float(b.float().norm()), 1e-12))


def _usada_mb(i):
    livre, total = torch.cuda.mem_get_info(i); return (total - livre) / 2 ** 20


def _teste(nome, prec, out, melhor, notas, criar, conta, ops, conferir, segundos, conta_no_chip=True):
    """um formato numa precisão: cria os tensores (a falta de memória vira nota, não derruba a medição), confere, cronometra e
    libera os tensores antes do próximo formato (há placas de 2 a 4 GB); com conta_no_chip=False o teste aparece, mas não entra
    no número do chip"""
    t = {'test': nome, 'precision': prec, 'runs_as': prec, 'throughput_tops': None, 'bandwidth_gb_s': None, 'latency_ms': None, 'error_pct': None,
         'checked': False}; out['tests'].append(t)                     # a CUDA roda no tipo do tensor: fp16 é fp16; _int_mm é int8
    dados = None
    try:
        dados = criar()
        ok, erro, texto = conferir(conta(*dados), *dados)
        t['error_pct'] = round(erro * 100, 3) if erro is not None and math.isfinite(erro) else None   # falha não é erro 0
        if not ok: notas.append(f'{prec} {nome}: {texto}'); return
        if prec == 'fp16' and 'startup_s' not in out: out['startup_s'] = round(time.perf_counter() - T0, 2)
        tops = round(ops * _vazao(lambda: conta(*dados), segundos) / 1e12, 1)
        t.update(throughput_tops=tops, latency_ms=_latencia_ms(lambda: conta(*dados)), checked=True); notas.append(f'{prec} {nome}: {tops} TOPS, {texto}')
        if conta_no_chip and (melhor[prec] is None or tops > melhor[prec][0]): melhor[prec] = (tops, nome)
    except Exception as e:                                                  # noqa: BLE001 — sem memória ou torch sem a operação
        notas.append(f'{prec} {nome}: not available ({str(e).splitlines()[0][:80]})')
    finally:
        del dados; torch.cuda.empty_cache()


def _mm_fp16(g, d, m, k, n):
    return (torch.randn(m, k, generator=g).to(d, torch.float16), (torch.randn(k, n, generator=g) * 0.05).to(d, torch.float16))


def _mm_int8(g, d, m, k, n):
    """A em ordem de linha e B em ordem de coluna: o layout que o int8 por Tensor Core espera (com B por linhas a biblioteca de
    matrizes cai num caminho lento: numa RTX de notebook, 21–24 TOPS contra 79–82)"""
    B = torch.randint(-127, 128, (k, n), generator=g, dtype=torch.int8).to(d).t().contiguous().t()
    return torch.randint(-127, 128, (m, k), generator=g, dtype=torch.int8).to(d), B


# o fp16 da matmul nos dois modos de acumulação: fp32, o padrão dos frameworks, é o fp16 do chip (comparável entre placas e
# ferramentas); fp16, o que o declarado das placas de consumo supõe (mais rápido nelas), aparece nos testes, fora do número do chip
# (sufixo do nome, acumula em fp16, conta no chip)
MODOS_FP16 = (('', False, True), (' (fp16 accumulate)', True, False))


@contextlib.contextmanager
def _modo_fp16(acumula):
    """liga a acumulação em fp16 da matmul enquanto mede e devolve o modo de antes no fim"""
    m = torch.backends.cuda.matmul; antes = getattr(m, 'allow_fp16_accumulation', False)
    if hasattr(m, 'allow_fp16_accumulation'): m.allow_fp16_accumulation = acumula
    try: yield
    finally:
        if hasattr(m, 'allow_fp16_accumulation'): m.allow_fp16_accumulation = antes


def _conv_fp16(g, d, c, h, lote):
    x = torch.randn(lote, c, h, h, generator=g).to(d, torch.float16).contiguous(memory_format=torch.channels_last)
    return x, (torch.randn(c, c, 3, 3, generator=g) * 0.02).to(d, torch.float16).contiguous(memory_format=torch.channels_last)


def _conf_mm_fp16(C, A, B):
    i = _linhas(C.shape[0]); e = _erro(C[i].cpu(), A[i].float().cpu() @ B.float().cpu())
    return e <= TOLERANCIA['fp16'], e, f'{len(i)} rows spread over the result vs CPU, relative error {e:.4f}'


def _conf_mm_int8(C, A, B):
    i = _linhas(C.shape[0]); ok = bool(torch.equal(C[i].cpu(), A[i].cpu().int() @ B.cpu().int()))
    return ok, (0.0 if ok else None), f'{len(i)} rows spread over the result vs CPU, ' + ('exact' if ok else 'different')


def _conf_conv(y, x, w):
    i = sorted({0, y.shape[0] // 2, y.shape[0] - 1})                         # a primeira, a do meio e a última imagem do lote
    e = _erro(y[i].cpu(), F.conv2d(x[i].float().cpu(), w.float().cpu(), padding=1))
    return e <= TOLERANCIA['fp16'], e, f'{len(i)} images of the batch vs CPU, relative error {e:.4f}'


def _atencao_fp16(g, d, cabecas, seq, dim, lote):
    return tuple((torch.randn(lote, cabecas, seq, dim, generator=g) * 0.5).to(d, torch.float16) for _ in range(3))


def _conf_atencao(y, q, k, v):
    i = sorted({0, y.shape[0] - 1})                                            # a primeira e a última sequência do lote
    ref = F.scaled_dot_product_attention(q[i].float().cpu(), k[i].float().cpu(), v[i].float().cpu())
    e = _erro(y[i].cpu(), ref)
    return e <= TOLERANCIA['fp16'], e, f'{len(i)} sequences of the batch vs CPU, relative error {e:.4f}'


def _computacao(d, g, segundos, out):
    melhor = {'fp16': None, 'int8': None}; notas = []; out['tests'] = []
    for nome, forma in FORMATOS:
        if forma[0] == 'mm':
            _, m, k, n = forma; ops = 2 * m * k * n
            for sufixo, acumula, no_chip in MODOS_FP16:
                if acumula and not hasattr(torch.backends.cuda.matmul, 'allow_fp16_accumulation'): continue
                with _modo_fp16(acumula):
                    _teste(nome + sufixo, 'fp16', out, melhor, notas, lambda: _mm_fp16(g, d, m, k, n), lambda A, B: A @ B, ops,
                           _conf_mm_fp16, segundos, conta_no_chip=no_chip)
            _teste(nome, 'int8', out, melhor, notas, lambda: _mm_int8(g, d, m, k, n), lambda A, B: torch._int_mm(A, B), ops, _conf_mm_int8, segundos)
        elif forma[0] == 'attn':                                              # o miolo de todo transformer, só em fp16
            _, cab, seq, dim, lote = forma; ops = 4 * lote * cab * seq * seq * dim
            _teste(nome, 'fp16', out, melhor, notas, lambda: _atencao_fp16(g, d, cab, seq, dim, lote),
                   lambda q, k, v: F.scaled_dot_product_attention(q, k, v), ops, _conf_atencao, segundos)
        else:
            _, c, h, lote = forma; ops = 2 * lote * c * c * 9 * h * h
            _teste(nome, 'fp16', out, melhor, notas, lambda: _conv_fp16(g, d, c, h, lote), lambda x, w: F.conv2d(x, w, padding=1), ops,
                   _conf_conv, segundos)
    notas.append('int4: not measured in this runtime (PyTorch has no native int4 matmul without extra libraries)')   # só a nota, sem medida
    for prec in ('fp16', 'int8'):
        out['checked'][prec] = melhor[prec] is not None
        if melhor[prec]: out[f'{prec}_tops'] = melhor[prec][0]
    out['int8_runs_as'] = 'int8' if melhor['int8'] else None
    out['check'].append('best: ' + ', '.join(f'{p} {m[1]}' for p, m in melhor.items() if m) + '; ' + '; '.join(notas))


def _banda(d, g, segundos, tamanhos, out, placa):
    """a banda em cada tamanho (MB) acima do dobro do L2 da placa, matriz × vetor fp16 conferida na CPU; vale o melhor que conferiu"""
    l2_mb = getattr(torch.cuda.get_device_properties(placa), 'L2_cache_size', 0) / 2 ** 20
    validos = [t for t in tamanhos if t >= 2 * l2_mb] or [max(tamanhos)]
    melhor, notas = None, []
    for mb in validos:
        k = int((mb * 2 ** 20 / 2) ** 0.5); nome = f'matrix x vector {mb} MB'
        t = {'test': nome, 'precision': 'fp16', 'runs_as': 'fp16', 'throughput_tops': None, 'bandwidth_gb_s': None, 'latency_ms': None,
             'error_pct': None, 'checked': False}; out['tests'].append(t)
        try:
            W = (torch.randn(k, k, generator=g) * 0.01).to(d, torch.float16); v = torch.randn(k, 1, generator=g).to(d, torch.float16)
            linhas = _linhas(k); y = W @ v; erro = _erro(y[linhas].cpu(), W[linhas].float().cpu() @ v.float().cpu())
            t['error_pct'] = round(erro * 100, 3) if math.isfinite(erro) else None
            if erro > TOLERANCIA['bandwidth']: notas.append(f'{nome}: relative error {erro:.4f}'); continue
            gb_s = round(W.numel() * 2 * _vazao(lambda: W @ v, segundos) / 1e9, 1)
            t.update(bandwidth_gb_s=gb_s, checked=True); notas.append(f'{nome}: {gb_s} GB/s, relative error {erro:.4f}')
            if melhor is None or gb_s > melhor[0]: melhor = (gb_s, nome)
        except Exception as e:                                              # noqa: BLE001 — sem memória para esse tamanho
            notas.append(f'{nome}: failed ({str(e).splitlines()[0][:80]})')
        finally:
            W = v = y = None; torch.cuda.empty_cache()
    out['checked']['bandwidth'] = melhor is not None
    if melhor: out['memory_bandwidth_gb_s'] = melhor[0]
    out['check'].append(f'bandwidth best: {melhor[1] if melhor else "none"} (sizes above twice the {l2_mb:.0f} MB L2); ' + '; '.join(notas))


def main(i, segundos, tamanhos=(128, 256, 512)):
    d = torch.device(f'cuda:{i}'); torch.cuda.init(); g = torch.Generator().manual_seed(0)
    out = {'checked': {}, 'check': [], 'precision': 'f16', 'compile_s': None}
    antes = _usada_mb(i)
    _computacao(d, g, segundos, out)
    _banda(d, g, segundos, tamanhos, out, i)
    h = torch.empty(TRANSFERENCIA_MB * 2 ** 20, dtype=torch.uint8).pin_memory(); x = torch.empty_like(h, device=d)
    taxa = _vazao(lambda: x.copy_(h, non_blocking=True), max(segundos / 2, 0.5))
    out['transfer_gb_s'] = round(TRANSFERENCIA_MB * 2 ** 20 * taxa / 1e9, 1)
    t = time.perf_counter(); del x, h; torch.cuda.synchronize(); torch.cuda.empty_cache(); out['release_s'] = round(time.perf_counter() - t, 3)
    out['memory_released'] = _usada_mb(i) <= antes + FOLGA_LIBERADA_MB
    out['check'] = '; '.join(out['check'])
    return out


if __name__ == '__main__':
    tamanhos = [int(x) for x in sys.argv[3].split(',')] if len(sys.argv) > 3 else [128, 256, 512]
    try: print(json.dumps(main(int(sys.argv[1]), float(sys.argv[2]) if len(sys.argv) > 2 else 2.0, tamanhos)))
    except Exception as e: print(json.dumps({'problem': f'the CUDA measurement failed: {str(e).splitlines()[0][:200]}'}))  # noqa: BLE001
