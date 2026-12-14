"""Runs in the Python that has PyTorch with CUDA: the measured AI capability of an NVIDIA card.
  python -I _measure_cuda.py <index> <seconds>  →  the last line is a JSON
Compute: a few FORMATS (square matmul, LLM prefill matmul, 3×3 convolution) in fp16 and, for the matmuls, in int8
(torch._int_mm, int32 accumulation); each one checked against the CPU (fp16: relative error of rows or of one image of the batch; int8:
exact); the best format that checked counts. Bandwidth: matrix × vector in fp16 (reads the whole matrix, like an LLM generating text).
Transfer: copy from RAM (pinned memory) to the card. Also: the time to the first checked result (startup_s), the time to
release (release_s) and whether the memory went back to the level it had before."""
import contextlib, time
T0 = time.perf_counter()
import json, math, os, sys

os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'    # the index is the nvidia-smi one (PCI order), not CUDA's 'fastest first'
import torch
import torch.nn.functional as F

FORMATS = (('matmul 4096', ('mm', 4096, 4096, 4096)), ('matmul 512x8192 (LLM prefill)', ('mm', 512, 8192, 8192)),
            ('matmul 8192', ('mm', 8192, 8192, 8192)), ('conv3x3 512ch 28x28 batch 8', ('conv', 512, 28, 8)),
            ('attention 32 heads x 512 x 128 batch 8 (transformer)', ('attn', 32, 512, 128, 8)))
TRANSFER_MB = 512
RELEASE_SLACK_MB = 64      # the memory goes back to the level it had before, within this slack
TOPS_DECIMALS = 2            # the same in every measuring script: a slow test (0.03 TOPS) is not shown as 0.0
SAMPLES = 24                 # checked rows spread from start to end, not just the first ones


def _rows(n):
    """SAMPLES indices from 0 to n-1, spread out (the start, the middle and the end are included)"""
    return sorted({round(i * (n - 1) / (SAMPLES - 1)) for i in range(SAMPLES)})
TOLERANCE = {'fp16': 0.01, 'bandwidth': 0.01}


TIME_WINDOWS = 3                   # the time of each test in 3 windows; the median counts (ADR-0006)


def _median(values):
    s = sorted(values); return s[len(s) // 2]


def _throughput(f, seconds, windows=TIME_WINDOWS):
    """runs per second: the median of 'windows' windows that add up to 'seconds' (each run awaited by synchronize)"""
    f(); torch.cuda.synchronize(); rates = []
    for _ in range(windows):
        n, t0 = 0, time.perf_counter()
        while time.perf_counter() - t0 < seconds / windows or n == 0:
            for _ in range(5): f()
            torch.cuda.synchronize(); n += 5
        rates.append(n / max(time.perf_counter() - t0, 1e-9))
    return _median(rates)


LATENCY_REPETITIONS = 10


def _latency_ms(f):
    """a single request: each run awaited to the end (synchronized); the median of LATENCY_REPETITIONS"""
    times = []
    for _ in range(LATENCY_REPETITIONS):
        t = time.perf_counter(); f(); torch.cuda.synchronize(); times.append((time.perf_counter() - t) * 1000)
    return round(sorted(times)[len(times) // 2], 3)


def _error(a, b): return float((a.float() - b.float()).norm() / max(float(b.float().norm()), 1e-12))


def _used_mb(i):
    free, total = torch.cuda.mem_get_info(i); return (total - free) / 2 ** 20


def _test(name, prec, out, best, notes, create, compute, ops, check, seconds, counts_for_chip=True):
    """one format in one precision: creates the tensors (running out of memory becomes a note, it does not break the measurement), checks,
    times and frees the tensors before the next format (there are 2 to 4 GB cards); with counts_for_chip=False the test shows up but
    does not count toward the chip number"""
    t = {'test': name, 'precision': prec, 'runs_as': prec, 'throughput_tops': None, 'bandwidth_gb_s': None, 'latency_ms': None, 'error_pct': None,
         'checked': False}; out['tests'].append(t)                     # CUDA runs in the tensor type: fp16 is fp16; _int_mm is int8
    data = None
    try:
        data = create()
        ok, error, text = check(compute(*data), *data)
        t['error_pct'] = round(error * 100, 3) if error is not None and math.isfinite(error) else None   # a failure is not an error of 0
        if not ok: notes.append(f'{prec} {name}: {text}'); return
        if prec == 'fp16' and 'startup_s' not in out: out['startup_s'] = round(time.perf_counter() - T0, 2)
        tops = round(ops * _throughput(lambda: compute(*data), seconds) / 1e12, TOPS_DECIMALS)
        t.update(throughput_tops=tops, latency_ms=_latency_ms(lambda: compute(*data)), checked=True); notes.append(f'{prec} {name}: {tops} TOPS, {text}')
        if counts_for_chip and (best[prec] is None or tops > best[prec][0]): best[prec] = (tops, name)
    except Exception as e:                                                  # noqa: BLE001 — out of memory or torch without the operation
        notes.append(f'{prec} {name}: not available ({str(e).splitlines()[0][:80]})')
    finally:
        del data; torch.cuda.empty_cache()


def _mm_fp16(g, d, m, k, n):
    return (torch.randn(m, k, generator=g).to(d, torch.float16), (torch.randn(k, n, generator=g) * 0.05).to(d, torch.float16))


def _mm_int8(g, d, m, k, n):
    """A in row-major order and B in column-major order: the layout the int8 Tensor Core path expects (with B row-major the matrix
    library falls onto a slow path: on a laptop RTX, 21–24 TOPS against 79–82)"""
    B = torch.randint(-127, 128, (k, n), generator=g, dtype=torch.int8).to(d).t().contiguous().t()
    return torch.randint(-127, 128, (m, k), generator=g, dtype=torch.int8).to(d), B


# the matmul fp16 in the two accumulation modes: fp32, the framework default, is the chip's fp16 (comparable across cards and
# tools); fp16, what the declared figure of consumer cards assumes (faster on them), shows up in the tests, outside the chip number
# (name suffix, accumulates in fp16, counts for the chip)
FP16_MODES = (('', False, True), (' (fp16 accumulate)', True, False))


@contextlib.contextmanager
def _fp16_mode(accumulate):
    """turns on fp16 accumulation of the matmul while measuring and restores the previous mode at the end"""
    m = torch.backends.cuda.matmul; before = getattr(m, 'allow_fp16_accumulation', False)
    if hasattr(m, 'allow_fp16_accumulation'): m.allow_fp16_accumulation = accumulate
    try: yield
    finally:
        if hasattr(m, 'allow_fp16_accumulation'): m.allow_fp16_accumulation = before


def _conv_fp16(g, d, c, h, batch):
    x = torch.randn(batch, c, h, h, generator=g).to(d, torch.float16).contiguous(memory_format=torch.channels_last)
    return x, (torch.randn(c, c, 3, 3, generator=g) * 0.02).to(d, torch.float16).contiguous(memory_format=torch.channels_last)


def _check_mm_fp16(C, A, B):
    i = _rows(C.shape[0]); e = _error(C[i].cpu(), A[i].float().cpu() @ B.float().cpu())
    return e <= TOLERANCE['fp16'], e, f'{len(i)} rows spread over the result vs CPU, relative error {e:.4f}'


def _check_mm_int8(C, A, B):
    i = _rows(C.shape[0]); ok = bool(torch.equal(C[i].cpu(), A[i].cpu().int() @ B.cpu().int()))
    return ok, (0.0 if ok else None), f'{len(i)} rows spread over the result vs CPU, ' + ('exact' if ok else 'different')


def _check_conv(y, x, w):
    i = sorted({0, y.shape[0] // 2, y.shape[0] - 1})                         # the first, the middle and the last image of the batch
    e = _error(y[i].cpu(), F.conv2d(x[i].float().cpu(), w.float().cpu(), padding=1))
    return e <= TOLERANCE['fp16'], e, f'{len(i)} images of the batch vs CPU, relative error {e:.4f}'


def _attention_fp16(g, d, heads, seq, dim, batch):
    return tuple((torch.randn(batch, heads, seq, dim, generator=g) * 0.5).to(d, torch.float16) for _ in range(3))


def _check_attention(y, q, k, v):
    i = sorted({0, y.shape[0] - 1})                                            # the first and the last sequence of the batch
    ref = F.scaled_dot_product_attention(q[i].float().cpu(), k[i].float().cpu(), v[i].float().cpu())
    e = _error(y[i].cpu(), ref)
    return e <= TOLERANCE['fp16'], e, f'{len(i)} sequences of the batch vs CPU, relative error {e:.4f}'


def _compute(d, g, seconds, out):
    best = {'fp16': None, 'int8': None}; notes = []; out['tests'] = []
    for format_name, shape in FORMATS:
        if shape[0] == 'mm':
            _, m, k, n = shape; ops = 2 * m * k * n
            for suffix, accumulate, in_chip in FP16_MODES:
                if accumulate and not hasattr(torch.backends.cuda.matmul, 'allow_fp16_accumulation'): continue
                with _fp16_mode(accumulate):
                    _test(format_name + suffix, 'fp16', out, best, notes, lambda: _mm_fp16(g, d, m, k, n), lambda A, B: A @ B, ops,
                           _check_mm_fp16, seconds, counts_for_chip=in_chip)
            _test(format_name, 'int8', out, best, notes, lambda: _mm_int8(g, d, m, k, n), lambda A, B: torch._int_mm(A, B), ops, _check_mm_int8, seconds)
        elif shape[0] == 'attn':                                              # the core of every transformer, fp16 only
            _, heads, seq, dim, batch = shape; ops = 4 * batch * heads * seq * seq * dim
            _test(format_name, 'fp16', out, best, notes, lambda: _attention_fp16(g, d, heads, seq, dim, batch),
                   lambda q, k, v: F.scaled_dot_product_attention(q, k, v), ops, _check_attention, seconds)
        else:
            _, c, h, batch = shape; ops = 2 * batch * c * c * 9 * h * h
            _test(format_name, 'fp16', out, best, notes, lambda: _conv_fp16(g, d, c, h, batch), lambda x, w: F.conv2d(x, w, padding=1), ops,
                   _check_conv, seconds)
    notes.append('int4: not measured in this runtime (PyTorch has no native int4 matmul without extra libraries)')   # only the note, no measurement
    for prec in ('fp16', 'int8'):
        out['checked'][prec] = best[prec] is not None
        if best[prec]: out[f'{prec}_tops'] = best[prec][0]
    out['int8_runs_as'] = 'int8' if best['int8'] else None
    out['check'].append('best: ' + ', '.join(f'{p} {m[1]}' for p, m in best.items() if m) + '; ' + '; '.join(notes))


def _bandwidth(d, g, seconds, sizes, out, card):
    """the bandwidth at each size (MB) above twice the card L2, fp16 matrix × vector checked on the CPU; the best that checked counts"""
    l2_mb = getattr(torch.cuda.get_device_properties(card), 'L2_cache_size', 0) / 2 ** 20
    valid = [t for t in sizes if t >= 2 * l2_mb] or [max(sizes)]
    best, notes = None, []
    for mb in valid:
        k = int((mb * 2 ** 20 / 2) ** 0.5); label = f'matrix x vector {mb} MB'
        t = {'test': label, 'precision': 'fp16', 'runs_as': 'fp16', 'throughput_tops': None, 'bandwidth_gb_s': None, 'latency_ms': None,
             'error_pct': None, 'checked': False}; out['tests'].append(t)
        try:
            W = (torch.randn(k, k, generator=g) * 0.01).to(d, torch.float16); v = torch.randn(k, 1, generator=g).to(d, torch.float16)
            rows = _rows(k); y = W @ v; error = _error(y[rows].cpu(), W[rows].float().cpu() @ v.float().cpu())
            t['error_pct'] = round(error * 100, 3) if math.isfinite(error) else None
            if error > TOLERANCE['bandwidth']: notes.append(f'{label}: relative error {error:.4f}'); continue
            gb_s = round(W.numel() * 2 * _throughput(lambda: W @ v, seconds) / 1e9, 1)
            t.update(bandwidth_gb_s=gb_s, checked=True); notes.append(f'{label}: {gb_s} GB/s, relative error {error:.4f}')
            if best is None or gb_s > best[0]: best = (gb_s, label)
        except Exception as e:                                              # noqa: BLE001 — out of memory for this size
            notes.append(f'{label}: failed ({str(e).splitlines()[0][:80]})')
        finally:
            W = v = y = None; torch.cuda.empty_cache()
    out['checked']['bandwidth'] = best is not None
    if best: out['memory_bandwidth_gb_s'] = best[0]
    out['check'].append(f'bandwidth best: {best[1] if best else "none"} (sizes above twice the {l2_mb:.0f} MB L2); ' + '; '.join(notes))


def main(i, seconds, sizes=(128, 256, 512)):
    d = torch.device(f'cuda:{i}'); torch.cuda.init(); g = torch.Generator().manual_seed(0)
    out = {'checked': {}, 'check': [], 'precision': 'f16', 'compile_s': None}
    before = _used_mb(i)
    _compute(d, g, seconds, out)
    _bandwidth(d, g, seconds, sizes, out, i)
    h = torch.empty(TRANSFER_MB * 2 ** 20, dtype=torch.uint8).pin_memory(); x = torch.empty_like(h, device=d)
    rate = _throughput(lambda: x.copy_(h, non_blocking=True), max(seconds / 2, 0.5))
    out['transfer_gb_s'] = round(TRANSFER_MB * 2 ** 20 * rate / 1e9, 1)
    t = time.perf_counter(); del x, h; torch.cuda.synchronize(); torch.cuda.empty_cache(); out['release_s'] = round(time.perf_counter() - t, 3)
    out['memory_released'] = _used_mb(i) <= before + RELEASE_SLACK_MB
    out['check'] = '; '.join(out['check'])
    return out


if __name__ == '__main__':
    sizes = [int(x) for x in sys.argv[3].split(',')] if len(sys.argv) > 3 else [128, 256, 512]
    try: print(json.dumps(main(int(sys.argv[1]), float(sys.argv[2]) if len(sys.argv) > 2 else 2.0, sizes)))
    except Exception as e: print(json.dumps({'problem': f'the CUDA measurement failed: {str(e).splitlines()[0][:200]}'}))  # noqa: BLE001
