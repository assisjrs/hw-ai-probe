"""Runs in the Python that has OpenVINO: one copy of the job of run benchmark concurrency (ADR-0026).
  python -I _load_openvino.py <device> <seconds> <memory MB to keep in use>
Prints {"ready": true} when it is set up, waits for a line on the input, runs matrix multiplications for the given seconds (one
request at a time, going around every model it keeps, so all the memory stays in use) and prints the throughput and the check.
The memory to keep is counted by what the process holds where the chip is the CPU: there the runtime keeps each matrix more than
once (about 50 MB for a model of 16 MB, OpenVINO 2026.5), and counting the size of the numbers would keep three times what was asked."""
import importlib.util, json, os, sys, time

import numpy as np
import openvino as ov
from openvino import opset13 as op

N = 2048
OPS = 2 * N ** 3
MODEL_MB = 2 * N * N * 2 // 2 ** 20           # its two matrices, in fp16
RAM_DEVICE = 'CPU'               # its models live in the RAM of this process, where what they take can be read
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


def _own_memory():
    """the module beside this script that counts what a job keeps (-I leaves the folder of the script out of the import path)"""
    spec = importlib.util.spec_from_file_location('_hw_ai_probe_own_memory', os.path.join(os.path.dirname(os.path.abspath(__file__)), '_own_memory.py'))
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module); return module


def main(dev, seconds, memory_mb):
    core = ov.Core(); requests, before, wrong = [], [], []; own = _own_memory(); start = own.mb() if dev == RAM_DEVICE else None
    def add():
        r, ref = _model(core, dev, len(requests)); y = np.array(r.infer(INPUT)[0]); wrong.append(_error(y, ref))
        requests.append(r); before.append(y)
    def held_mb(count):
        if not wrong[-1] <= TOLERANCE: return memory_mb                   # a wrong result ends it here
        now = own.mb() if start is not None else None
        return count * MODEL_MB if now is None else now - start
    own.fill(memory_mb, add, held_mb)
    if not wrong[-1] <= TOLERANCE: return {'problem': f'the result differs from the CPU (relative error {wrong[-1]:.4f})'}
    print(json.dumps({'ready': True}), flush=True)
    if not sys.stdin.readline(): return {'problem': 'it was not started'}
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
