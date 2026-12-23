"""Runs in the Python that has PyTorch with CUDA: one copy of the job of run benchmark concurrency (ADR-0026).
  python -I _load_cuda.py <index> <seconds> <pieces to keep>
Says {"ready": true, "pieces", "piece_mb"} when it is set up and obeys the lines of _load_steps.py: more pieces to keep, then the start.
It multiplies fp16 matrices for the given seconds (each run awaited, going around every pair it keeps, so all the memory stays in
use) and prints the throughput and the check. A piece is one pair of matrices; who opened the copy reads the memory of the card and
says how many to keep."""
import importlib.util, json, os, sys, time

os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'    # the index is the nvidia-smi one
import torch

N = 4096
OPS = 2 * N ** 3
PAIR_MB = 2 * N * N * 2 // 2 ** 20            # the numbers of one piece: two fp16 matrices
SAMPLE_ROWS = (0, N // 3, N // 2, N - 1)
TOLERANCE = 0.01                 # against the CPU
SAME_TOLERANCE = 1e-3            # the same pair on the same card, before and after the load


def _error(a, b): return float((a.float() - b.float()).norm() / max(float(b.float().norm()), 1e-12))


def _pair(d, g):
    return (torch.randn(N, N, generator=g, device=d, dtype=torch.float16), torch.randn(N, N, generator=g, device=d, dtype=torch.float16) * 0.05)


def _steps():
    """the module beside this script with the lines a copy obeys (-I leaves the folder of the script out of the import path)"""
    spec = importlib.util.spec_from_file_location('_hw_ai_probe_load_steps', os.path.join(os.path.dirname(os.path.abspath(__file__)), '_load_steps.py'))
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module); return module


def main(index, seconds, pieces):
    d = torch.device(f'cuda:{index}'); g = torch.Generator(device=d).manual_seed(0); rows = list(SAMPLE_ROWS); pairs, before = [], []
    sample = lambda p: (p[0] @ p[1])[rows].cpu()
    def add(count):
        for _ in range(count): pairs.append(_pair(d, g)); before.append(sample(pairs[-1]))     # also the warm-up
        torch.cuda.synchronize()
    add(max(1, pieces))
    A, B = pairs[0]; error = _error(before[0], A[rows].float().cpu() @ B.float().cpu())
    if not error <= TOLERANCE: return {'problem': f'the result differs from the CPU (relative error {error:.4f})'}
    if not _steps().wait_for_start(add, lambda: len(pairs), PAIR_MB): return {'problem': 'it was not started'}
    times, t0 = [], time.perf_counter()
    while not times or time.perf_counter() - t0 < seconds:
        A, B = pairs[len(times) % len(pairs)]; t = time.perf_counter(); A @ B; torch.cuda.synchronize(); times.append(time.perf_counter() - t)
    spent = time.perf_counter() - t0
    drift = max(_error(sample(p), b) for p, b in zip(pairs, before))
    if not drift <= SAME_TOLERANCE: return {'problem': f'the result changed under load (relative error {drift:.4f})'}
    return {'throughput_tops': round(OPS * len(times) / spent / 1e12, 3), 'latency_ms': round(sorted(times)[len(times) // 2] * 1000, 2),
            'longest_run_ms': round(max(times) * 1000, 2), 'checked': True}


if __name__ == '__main__':
    try: print(json.dumps(main(int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]))), flush=True)
    except Exception as e: print(json.dumps({'problem': str(e).splitlines()[0][:200] if str(e) else type(e).__name__}), flush=True)  # noqa: BLE001
