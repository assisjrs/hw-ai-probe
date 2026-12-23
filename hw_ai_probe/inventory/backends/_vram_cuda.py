"""Runs in the Python that has PyTorch with CUDA: the job of run benchmark vram (ADR-0027).
  python -I _vram_cuda.py <index> <time limit s> <spill share>  →  the last line is a JSON
Keeps one more block of numbers on the card at each step and reads all of them: the sum checks every block, and the rate shows when
part of them left the card (the Windows driver moves them to the RAM instead of refusing). It stops at the first sign of it."""
import json, os, sys, time

os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'    # the index is the nvidia-smi one
import torch

BLOCK_MB = 256
STEPS = 64                       # a big card uses bigger blocks, to stay within this many steps
PAST_THE_END_MB = 1024           # a system that never refuses nor slows down is not followed further than this past the card
READ_S = 0.1                     # each reading repeats until it takes this long
TRIES = 3                        # a slow reading counts only when it repeats: another program may have used the card


def _expected(i, n): return n * (n - 1) // 2 + i * n


def _read(blocks, n):
    """(GB/s, every sum is right) of reading everything that is kept"""
    ok, passes, t0 = True, 0, time.perf_counter()
    while passes == 0 or time.perf_counter() - t0 < READ_S:
        sums = torch.stack([b.sum(dtype=torch.int64) for b in blocks]).tolist(); passes += 1
        ok = ok and sums == [_expected(i, n) for i in range(len(blocks))]
    return passes * len(blocks) * n * 4 / 1e9 / (time.perf_counter() - t0), ok


def main(index, limit_s, share):
    t0 = time.perf_counter(); d = torch.device(f'cuda:{index}'); torch.cuda.init()
    free, total = (x // 2 ** 20 for x in torch.cuda.mem_get_info(index))
    block_mb = max(BLOCK_MB, -(-total // STEPS)); n = block_mb * 2 ** 20 // 4; blocks, steps, best = [], [], 0.0
    out = {'memory_mb': total, 'free_memory_mb': free, 'steps': steps, 'ended': 'size'}
    while (len(blocks) + 1) * block_mb <= total + PAST_THE_END_MB:
        if time.perf_counter() - t0 > limit_s: out['ended'] = 'time'; break
        try:
            blocks.append(torch.arange(n, device=d, dtype=torch.int32).add_(len(blocks)))
            rate, ok = _read(blocks, n)
            for _ in range(TRIES - 1):
                if not ok or rate >= share * best: break
                again, ok = _read(blocks, n); rate = max(rate, again)
        except torch.cuda.OutOfMemoryError: out['ended'] = 'refused'; break
        steps.append({'held_mb': len(blocks) * block_mb, 'bandwidth_gb_s': round(rate, 1), 'checked': ok}); best = max(best, rate)
        if not ok or rate < share * best: break
    if not steps: return {'problem': f'the card refused the first {block_mb} MB', 'hint': 'close the programs that use the card and run it again'}
    return out


if __name__ == '__main__':
    try: print(json.dumps(main(int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]))))
    except Exception as e: print(json.dumps({'problem': f'the memory measurement failed: {str(e).splitlines()[0][:200] if str(e) else type(e).__name__}'}))  # noqa: BLE001
