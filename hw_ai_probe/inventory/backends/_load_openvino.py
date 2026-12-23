"""Runs in the Python that has OpenVINO: one copy of the job of run benchmark concurrency (ADR-0026).
  python -I _load_openvino.py <device> <seconds> <pieces to keep>
Says {"ready": true, "pieces", "piece_mb"} when it is set up and obeys the lines of _load_steps.py: more pieces to keep, then the start.
It runs matrix multiplications for the given seconds (one request at a time, going around every model it keeps, so all the memory
stays in use) and prints the throughput and the check. A piece is one model; how much memory it really takes depends on the chip (the
CPU keeps about 50 MB for its 16 MB of numbers, OpenVINO 2026.5), so who opened the copy reads it and says how many to keep."""
import importlib.util, json, os, sys, time

import numpy as np
import openvino as ov
from openvino import opset13 as op

N = 2048
OPS = 2 * N ** 3
MODEL_MB = 2 * N * N * 2 // 2 ** 20           # the numbers of one piece: its two matrices, in fp16
TOLERANCE = 0.02                 # against NumPy
SAME_TOLERANCE = 1e-3            # the same model on the same chip, before and after the load
INPUT = {0: np.array([0.0], dtype=np.float32)}


def _error(a, b): return float(np.linalg.norm(np.float64(a) - np.float64(b)) / max(np.linalg.norm(np.float64(b)), 1e-12))


def _model(core, dev, seed):
    """(the request, the NumPy reference): the matrices live on the chip and only the maximum of each row comes back"""
    rng = np.random.default_rng(seed); A = rng.standard_normal((N, N), dtype=np.float32); W = rng.standard_normal((N, N), dtype=np.float32) * 0.05
    x = op.parameter([1], ov.Type.f32); y = op.matmul(op.add(op.constant(A), x), op.constant(W), False, False)
    model = ov.Model([op.reduce_max(y, op.constant(np.array([1], dtype=np.int64)), False)], [x])
    request = core.compile_model(model, dev, {'PERFORMANCE_HINT': 'LATENCY', 'INFERENCE_PRECISION_HINT': 'f16'}).create_infer_request()
    return request, (A @ W).max(axis=1)


def _steps():
    """the module beside this script with the lines a copy obeys (-I leaves the folder of the script out of the import path)"""
    spec = importlib.util.spec_from_file_location('_hw_ai_probe_load_steps', os.path.join(os.path.dirname(os.path.abspath(__file__)), '_load_steps.py'))
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module); return module


def main(dev, seconds, pieces):
    core = ov.Core(); requests, before = [], []
    def add(count):
        for _ in range(count):
            r, ref = _model(core, dev, len(requests)); y = np.array(r.infer(INPUT)[0]); error = _error(y, ref)
            if not error <= TOLERANCE: raise ValueError(f'the result differs from the CPU (relative error {error:.4f})')
            requests.append(r); before.append(y)
    add(max(1, pieces))
    if not _steps().wait_for_start(add, lambda: len(requests), MODEL_MB): return {'problem': 'it was not started'}
    times, t0 = [], time.perf_counter()
    while not times or time.perf_counter() - t0 < seconds:
        t = time.perf_counter(); requests[len(times) % len(requests)].infer(INPUT); times.append(time.perf_counter() - t)
    spent = time.perf_counter() - t0
    drift = max(_error(r.infer(INPUT)[0], b) for r, b in zip(requests, before))
    if not drift <= SAME_TOLERANCE: return {'problem': f'the result changed under load (relative error {drift:.4f})'}
    return {'throughput_tops': round(OPS * len(times) / spent / 1e12, 3), 'latency_ms': round(sorted(times)[len(times) // 2] * 1000, 2),
            'longest_run_ms': round(max(times) * 1000, 2), 'checked': True}


if __name__ == '__main__':
    try: print(json.dumps(main(sys.argv[1], float(sys.argv[2]), int(sys.argv[3]))), flush=True)
    except Exception as e: print(json.dumps({'problem': str(e).splitlines()[0][:200] if str(e) else type(e).__name__}), flush=True)  # noqa: BLE001
