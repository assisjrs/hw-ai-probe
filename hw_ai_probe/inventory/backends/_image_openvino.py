"""Runs in the Python that has OpenVINO: the job of run benchmark image (ADR-0028).
  python -I _image_openvino.py <device> <seconds per test> <time limit s>  →  the last line is a JSON
Each effect takes a 1080p frame of bytes from the RAM and gives bytes back in the RAM; the result is compared with the same math in NumPy."""
import json, math, os, sys, threading, time

import numpy as np
import openvino as ov
from openvino import opset13 as op

HEIGHT, WIDTH = 1080, 1920
BLUR, SHARPEN, GLOW = (8.0, 24), (1.5, 5), (6.0, 18)     # (sigma, radius) of the Gaussian of each effect
SHARPEN_AMOUNT, GLOW_AMOUNT = 0.8, 0.35
TINT = (1.05, 1.0, 0.92)
TOLERANCE = 0.01                 # mean difference, as a share of the full range
TIME_WINDOWS = 3                 # the median of 3 windows (ADR-0006)
COMPILE_LIMIT_S = 60              # an effect that is not compiled by then is left out (an NPU did not finish the blur; the glow took 27 s)


def _kernel(sigma, radius):
    t = np.arange(-radius, radius + 1, dtype=np.float32); k = np.exp(-t ** 2 / (2 * sigma ** 2)); return (k / k.sum()).astype(np.float32)


VIGNETTE = ((1 - 0.3 * (np.linspace(-1, 1, HEIGHT)[:, None] ** 2 + np.linspace(-1, 1, WIDTH)[None] ** 2))[None, None]
            * np.array(TINT)[None, :, None, None]).astype(np.float32)


class Numpy:
    """the reference: each operation written out in NumPy"""
    @staticmethod
    def blur(x, sigma, radius):
        k = _kernel(sigma, radius)
        for axis in (3, 2):
            p = np.pad(x, [(radius, radius) if a == axis else (0, 0) for a in range(4)], mode='edge'); n = x.shape[axis]
            x = sum(w * p.take(np.arange(i, i + n), axis=axis) for i, w in enumerate(k))
        return x

    @staticmethod
    def half(x): return (x[:, :, ::2, ::2] + x[:, :, 1::2, ::2] + x[:, :, ::2, 1::2] + x[:, :, 1::2, 1::2]) / 4

    @staticmethod
    def double(x):
        for axis in (2, 3):
            n = x.shape[axis]; at = np.clip((np.arange(2 * n) + 0.5) / 2 - 0.5, 0, n - 1); low = np.floor(at).astype(int); high = np.minimum(low + 1, n - 1)
            w = (at - low).astype(np.float32).reshape([-1 if a == axis else 1 for a in range(4)])
            x = x.take(low, axis=axis) * (1 - w) + x.take(high, axis=axis) * w
        return x

    @staticmethod
    def constant(v): return np.asarray(v, dtype=np.float32)

    @staticmethod
    def clamp(x): return np.clip(x, 0, 1)


class Graph:
    """the same operations as an OpenVINO model"""
    @staticmethod
    def blur(x, sigma, radius):
        """the channels go as a batch of one-channel images: a depthwise convolution this wide never finished compiling on the CPU
        (OpenVINO 2026.5, 49 values)"""
        k = _kernel(sigma, radius); shape = list(x.get_output_shape(0)); integers = lambda v: op.constant(np.array(v, dtype=np.int64))
        x = op.reshape(x, integers([3, 1, *shape[2:]]), False)
        for weights, pad in ((k.reshape(1, 1, 1, -1), (0, 0, 0, radius)), (k.reshape(1, 1, -1, 1), (0, 0, radius, 0))):
            x = op.convolution(op.pad(x, integers(pad), integers(pad), 'edge'), op.constant(weights), [1, 1], [0, 0], [0, 0], [1, 1])
        return op.reshape(x, integers(shape), False)

    @staticmethod
    def half(x): return op.avg_pool(x, [2, 2], [0, 0], [0, 0], [2, 2], True)

    @staticmethod
    def double(x):
        return op.interpolate(x, op.constant(np.array([2, 2], dtype=np.float32)), 'linear_onnx', 'scales', coordinate_transformation_mode='half_pixel',
                              axes=op.constant(np.array([2, 3], dtype=np.int64)))

    @staticmethod
    def constant(v): return op.constant(np.asarray(v, dtype=np.float32))

    @staticmethod
    def clamp(x): return op.clamp(x, 0.0, 1.0)


def _blur(m, x): return m.blur(x, *BLUR)
def _sharpen(m, x): return x + m.constant(SHARPEN_AMOUNT) * (x - m.blur(x, *SHARPEN))
def _glow(m, x): return m.constant(1 - GLOW_AMOUNT) * x + m.constant(GLOW_AMOUNT) * m.double(m.blur(m.half(x), *GLOW))
def _vignette(m, x): return x * m.constant(VIGNETTE)


def _chain(m, x):
    for effect in (_blur, _sharpen, _glow): x = m.clamp(effect(m, x))
    return _vignette(m, x)


EFFECTS = (('blur', _blur), ('sharpen', _sharpen), ('glow (resize and blend)', _glow), ('vignette and tint', _vignette), ('all in a row', _chain))


def _model(effect):
    frame = op.parameter([1, HEIGHT, WIDTH, 3], ov.Type.u8)
    order = lambda *v: op.constant(np.array(v, dtype=np.int64))
    x = op.transpose(op.convert(frame, ov.Type.f32), order(0, 3, 1, 2)) * Graph.constant(1 / 255)
    y = Graph.clamp(effect(Graph, x)) * Graph.constant(255) + Graph.constant(0.5)
    return ov.Model([op.convert(op.transpose(op.floor(y), order(0, 2, 3, 1)), ov.Type.u8)], [frame])


def _reference(effect, frame):
    x = frame.astype(np.float32).transpose(0, 3, 1, 2) / 255
    return (np.clip(effect(Numpy, x), 0, 1) * 255 + 0.5).astype(np.uint8).transpose(0, 2, 3, 1)


def _frame():
    """a gradient with noise: smooth areas and detail"""
    y, x = np.linspace(0, 160, HEIGHT)[:, None, None], np.linspace(0, 60, WIDTH)[None, :, None]
    return (y + x + np.random.default_rng(0).random((HEIGHT, WIDTH, 3)) * 35).astype(np.uint8)[None]


def _within(seconds, work):
    """(True, what work() gave) when it ends within 'seconds'; (False, None) when it goes on, in a thread that nothing waits for"""
    box = {}
    def run():
        try: box['value'] = work()
        except Exception as e: box['error'] = e                            # noqa: BLE001 — raised again below, in the caller
    thread = threading.Thread(target=run, daemon=True); thread.start(); thread.join(seconds)
    if thread.is_alive(): return False, None
    if 'error' in box: raise box['error']
    return True, box['value']


def main(dev, seconds, limit_s):
    t0 = time.perf_counter(); core = ov.Core(); frame = _frame(); tests, notes = [], []
    for name, effect in EFFECTS:
        if time.perf_counter() - t0 > limit_s: notes.append(f'{name}: left out (the measure reached its time limit)'); continue
        t = {'test': name, 'image_fps': None, 'latency_ms': None, 'error_pct': None, 'checked': False}; tests.append(t)
        try:
            wait = min(COMPILE_LIMIT_S, max(0.0, limit_s - (time.perf_counter() - t0)))
            compiled, model = _within(wait, lambda: core.compile_model(_model(effect), dev, {'PERFORMANCE_HINT': 'LATENCY'}))
            if not compiled: notes.append(f'{name}: left out (it did not compile in {wait:.0f} s on this chip)'); continue
            r = model.create_infer_request()
            y = np.array(r.infer({0: frame})[0]); error = float(np.abs(y.astype(np.int16) - _reference(effect, frame)).mean()) / 255
            t['error_pct'] = round(error * 100, 3) if math.isfinite(error) else None
            if not error <= TOLERANCE: notes.append(f'{name}: differs from NumPy by {error:.4f}'); continue
            rates, times = [], []
            for _ in range(TIME_WINDOWS):
                n, w0 = 0, time.perf_counter()
                while n == 0 or time.perf_counter() - w0 < seconds / TIME_WINDOWS:
                    s = time.perf_counter(); r.infer({0: frame}); times.append(time.perf_counter() - s); n += 1
                rates.append(n / (time.perf_counter() - w0))
            t.update(image_fps=round(sorted(rates)[len(rates) // 2], 1), latency_ms=round(sorted(times)[len(times) // 2] * 1000, 2), checked=True)
        except Exception as e: notes.append(f'{name}: failed ({str(e).splitlines()[0][:100] if str(e) else type(e).__name__})')  # noqa: BLE001
    return {'tests': tests, 'check': '; '.join([f'{WIDTH}x{HEIGHT} frames, each effect compared with the same math in NumPy', *notes])}


if __name__ == '__main__':
    try: print(json.dumps(main(sys.argv[1], float(sys.argv[2]), float(sys.argv[3]))))
    except Exception as e: print(json.dumps({'problem': f'the image measurement failed: {str(e).splitlines()[0][:200] if str(e) else type(e).__name__}'}))  # noqa: BLE001
    sys.stdout.flush(); os._exit(0)                                        # a compilation left running must not hold the answer
