"""Runs in the Python that has PyTorch with CUDA: the job of run benchmark image (ADR-0028).
  python -I _image_cuda.py <index> <seconds per test> <time limit s>  →  the last line is a JSON
Each effect takes a 1080p frame of bytes from the RAM and gives bytes back in the RAM; the result is compared with the same math on the CPU."""
import json, math, os, sys, time

os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'    # the index is the nvidia-smi one
import torch
import torch.nn.functional as F

HEIGHT, WIDTH = 1080, 1920
BLUR, SHARPEN, GLOW = (8.0, 24), (1.5, 5), (6.0, 18)     # (sigma, radius) of the Gaussian of each effect
SHARPEN_AMOUNT, GLOW_AMOUNT = 0.8, 0.35
TINT = (1.05, 1.0, 0.92)
TOLERANCE = 0.01                 # mean difference, as a share of the full range
TIME_WINDOWS = 3                 # the median of 3 windows (ADR-0006)


def _blur(x, sigma, radius):
    t = torch.arange(-radius, radius + 1, device=x.device, dtype=torch.float32); k = torch.exp(-t ** 2 / (2 * sigma ** 2)); k = k / k.sum()
    x = F.conv2d(F.pad(x, (radius, radius, 0, 0), mode='replicate'), k.view(1, 1, 1, -1).repeat(3, 1, 1, 1), groups=3)
    return F.conv2d(F.pad(x, (0, 0, radius, radius), mode='replicate'), k.view(1, 1, -1, 1).repeat(3, 1, 1, 1), groups=3)


def _sharpen(x): return x + SHARPEN_AMOUNT * (x - _blur(x, *SHARPEN))


def _glow(x):
    half = _blur(F.avg_pool2d(x, 2), *GLOW)
    return (1 - GLOW_AMOUNT) * x + GLOW_AMOUNT * F.interpolate(half, scale_factor=2, mode='bilinear', align_corners=False)


def _vignette(x):
    y = torch.linspace(-1, 1, HEIGHT, device=x.device).view(1, 1, -1, 1); z = torch.linspace(-1, 1, WIDTH, device=x.device).view(1, 1, 1, -1)
    return x * (1 - 0.3 * (y ** 2 + z ** 2)) * torch.tensor(TINT, device=x.device).view(1, 3, 1, 1)


def _chain(x): return _vignette(_glow(_sharpen(_blur(x, *BLUR).clamp(0, 1)).clamp(0, 1)).clamp(0, 1))


EFFECTS = (('blur', lambda x: _blur(x, *BLUR)), ('sharpen', _sharpen), ('glow (resize and blend)', _glow), ('vignette and tint', _vignette),
           ('all in a row', _chain))


def _apply(effect, frame, d):
    x = frame.to(d).permute(2, 0, 1)[None].float() / 255
    return (effect(x).clamp(0, 1) * 255 + 0.5).to(torch.uint8)[0].permute(1, 2, 0).cpu()


def _frame():
    """a gradient with noise: smooth areas and detail"""
    g = torch.Generator().manual_seed(0); y = torch.linspace(0, 160, HEIGHT).view(-1, 1, 1); x = torch.linspace(0, 60, WIDTH).view(1, -1, 1)
    return (y + x + torch.rand(HEIGHT, WIDTH, 3, generator=g) * 35).to(torch.uint8)


def main(index, seconds, limit_s):
    t0 = time.perf_counter(); d = torch.device(f'cuda:{index}'); frame = _frame(); tests, notes = [], []
    for name, effect in EFFECTS:
        if time.perf_counter() - t0 > limit_s: notes.append(f'{name}: left out (the measure reached its time limit)'); continue
        t = {'test': name, 'image_fps': None, 'latency_ms': None, 'error_pct': None, 'checked': False}; tests.append(t)
        try:
            y = _apply(effect, frame, d); ref = _apply(effect, frame, torch.device('cpu'))
            error = float((y.float() - ref.float()).abs().mean()) / 255; t['error_pct'] = round(error * 100, 3) if math.isfinite(error) else None
            if not error <= TOLERANCE: notes.append(f'{name}: differs from the CPU by {error:.4f}'); continue
            rates, times = [], []
            for _ in range(TIME_WINDOWS):
                n, w0 = 0, time.perf_counter()
                while n == 0 or time.perf_counter() - w0 < seconds / TIME_WINDOWS:
                    s = time.perf_counter(); _apply(effect, frame, d); times.append(time.perf_counter() - s); n += 1
                rates.append(n / (time.perf_counter() - w0))
            t.update(image_fps=round(sorted(rates)[len(rates) // 2], 1), latency_ms=round(sorted(times)[len(times) // 2] * 1000, 2), checked=True)
        except Exception as e: notes.append(f'{name}: failed ({str(e).splitlines()[0][:100] if str(e) else type(e).__name__})')  # noqa: BLE001
    return {'tests': tests, 'check': '; '.join([f'{WIDTH}x{HEIGHT} frames, each effect compared with the same math on the CPU', *notes])}


if __name__ == '__main__':
    try: print(json.dumps(main(int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]))))
    except Exception as e: print(json.dumps({'problem': f'the image measurement failed: {str(e).splitlines()[0][:200] if str(e) else type(e).__name__}'}))  # noqa: BLE001
