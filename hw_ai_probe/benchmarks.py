"""Quick benchmarks, standard library only: memory (copying a block) and disk (sequential write and read of a temporary file).
Each returns {"benchmark", "device", "result", "elapsed_s", "checked", "check"}; the check is mandatory: the hash of what was
read/copied must match the hash of what was written/the original (checked=false says it did not match).
It measures, it does not decide: nothing here chooses where to run; the disk benchmark only runs in the folder the caller gives."""
import ctypes, hashlib, mmap, os, re, shutil, sys, tempfile, threading, time

from hw_ai_probe import screen
from hw_ai_probe.console import Error
from hw_ai_probe.inventory import common

MB = 1048576
DEFAULT_BLOCK_MB = 128
CACHE_FACTOR = 8               # ADR-0016: a block under this many times the largest CPU cache measures the cache and each copy's cost, not the RAM
RAM_BLOCK_MB = 64              # that limit when the cache size is unknown
MAX_DEFAULT_BLOCK_MB = 1024    # the default block stops here, so the benchmark stays quick (a bigger one: --size-mb)
TARGET_TIME_S = 2.0
MIN_REPETITIONS = 3
DEFAULT_FILE_MB = 256
DISK_CHUNK = 4 * MB
ALIGNMENT = MB                  # uncached reads need buffer, size and position to be multiples of the sector size (512 B to 4 KiB); 1 MiB fits all
FREE_MEMORY_SHARE = 0.75      # the two copies of the block may take at most this share of the free memory (the rest is the system's)
MAX_THREADS = 8               # cap on memory-copy threads: going beyond it adds almost nothing and only contends for the bus


def _default_threads():
    return max(1, min(os.cpu_count() or 1, MAX_THREADS))


def _slices(n, parts):
    """split n bytes into up to `parts` contiguous ranges (start, end), with no gap or overlap; the first ones take the division remainder"""
    parts = max(1, min(int(parts), n)) if n > 0 else 1
    base, rest = divmod(n, parts); slices, start = [], 0
    for i in range(parts):
        end = start + base + (1 if i < rest else 0)
        if end > start: slices.append((start, end))
        start = end
    return slices


def _copy_in_threads(destination, origin, threads, move=ctypes.memmove):
    """each thread copies its own range with memmove (ctypes releases the GIL during the call); destination is a bytearray, origin is bytes/bytearray"""
    n = len(origin)
    dst = ctypes.addressof((ctypes.c_char * n).from_buffer(destination))
    src = (ctypes.cast(ctypes.c_char_p(origin), ctypes.c_void_p).value if isinstance(origin, bytes)
           else ctypes.addressof((ctypes.c_char * n).from_buffer(origin)))                     # bytes is not copied: take the address of the object itself
    slices = _slices(n, threads)
    if len(slices) == 1: move(dst, src, n); return
    ts = [threading.Thread(target=move, args=(dst + start, src + start, end - start)) for start, end in slices]
    for t in ts: t.start()
    for t in ts: t.join()


def _available_mb():
    from hw_ai_probe import usage
    return usage.free_for_programs_mb()


def _cache_mb(): return common.largest_cache_mb()


def _fits_mb(free_mb):
    """the biggest block whose two copies fit in FREE_MEMORY_SHARE of the free memory"""
    return int(free_mb * FREE_MEMORY_SHARE / 2)


def ram_block(size_mb, cache_mb, available_mb):
    """(block to copy in MB, the smallest block that measures the RAM on this machine), per ADR-0016: the limit is CACHE_FACTOR times
    the largest CPU cache (RAM_BLOCK_MB if unknown); without size_mb the block is DEFAULT_BLOCK_MB or that limit, the bigger, up to
    MAX_DEFAULT_BLOCK_MB (a quick benchmark) and within the free memory"""
    limit = int(CACHE_FACTOR * cache_mb) if cache_mb else RAM_BLOCK_MB
    if size_mb: return int(size_mb), limit
    block = min(max(DEFAULT_BLOCK_MB, limit), MAX_DEFAULT_BLOCK_MB)
    return (min(block, _fits_mb(available_mb)) if available_mb is not None else block), limit


def _small_block_note(block, limit, cache, free, chosen):
    """why a block under the limit does not measure the RAM, and what to do that will work"""
    why = f'{CACHE_FACTOR}x the largest CPU cache, {cache:g} MB' if cache else 'the CPU cache size is unknown'
    head = f'the block of {block} MB is under the {limit} MB ({why}) that measure the RAM here, so it also measures the CPU cache and the cost of each copy'
    if free is not None and _fits_mb(free) < limit: return f'{head}; the free memory ({free} MB) does not hold a bigger one'
    if chosen: return f'{head}; use --size-mb {limit} or more'
    return f'{head}; the default block stops at {MAX_DEFAULT_BLOCK_MB} MB to stay quick: use --size-mb {limit} to measure the RAM'


def memory(size_mb=None, target_time_s=TARGET_TIME_S, copy_fn=_copy_in_threads, threads=None, available_mb=_available_mb, cache_mb=_cache_mb):
    """copy a block of size_mb in memory several times (>= MIN_REPETITIONS, up to target_time_s) in `threads` threads
    (default: min(CPUs, MAX_THREADS)); GB/s = 1e9 bytes per second; copy_fn(destination, origin, threads) is injectable.
    Without size_mb the block follows the CPU cache (ram_block). The block is allocated twice: one that does not fit in
    FREE_MEMORY_SHARE of the free memory is refused before allocating (an operating system that lends memory it does not have would
    send the machine into swap)"""
    free, cache, chosen = available_mb(), cache_mb(), bool(size_mb)
    size_mb, limit = ram_block(size_mb, cache, free)
    close = 'close some programs and try again'
    if size_mb < 1: raise Error(f'not enough free memory for the memory benchmark: {free} MB are free', close)
    lit, t0 = screen.state(), time.perf_counter(); n = int(size_mb) * MB; threads = int(threads) if threads else _default_threads()
    if free is not None and 2 * int(size_mb) > free * FREE_MEMORY_SHARE:
        raise Error(f'a {size_mb} MB block needs about {2 * int(size_mb)} MB of free memory; {free} MB are free',
                    f'use a smaller block: --size-mb {_fits_mb(free)} or less' if _fits_mb(free) >= 1 else close)
    try:
        destination = bytearray(n); origin = os.urandom(n)
    except (MemoryError, OverflowError, ValueError):
        raise Error(f'not enough memory for a {size_mb} MB block', 'use a smaller block: --size-mb <number>') from None
    reps, t_start = 0, time.perf_counter()
    while reps < MIN_REPETITIONS or time.perf_counter() - t_start < target_time_s:
        copy_fn(destination, origin, threads); reps += 1
    spent = time.perf_counter() - t_start
    same = hashlib.sha256(destination).digest() == hashlib.sha256(origin).digest()
    copy_rate = reps * n / 1e9 / spent
    note = {'note': _small_block_note(int(size_mb), limit, cache, free, chosen)} if int(size_mb) < limit else {}
    return {'benchmark': 'memory', 'device': 'memory',
            'result': {'copy_gb_s': round(copy_rate, 3), 'read_write_gb_s': round(2 * copy_rate, 3), 'block_mb': int(size_mb), 'repetition_count': reps,
                       'thread_count': threads},
            'screen_state': screen.over(lit, screen.state()), 'elapsed_s': round(time.perf_counter() - t0, 3), 'checked': same,
            'check': f'sha256 of destination equals sha256 of source ({size_mb} MB)' if same
                     else 'mismatch: sha256 of destination differs from source (the copy did not reproduce the data)', **note}


def _read_discarding(filepath, block):
    with open(filepath, 'rb', buffering=0) as f:
        while f.read(block): pass


def _file_hash(filepath, block):
    h = hashlib.sha256()
    with open(filepath, 'rb', buffering=0) as f:
        for part in iter(lambda: f.read(block), b''): h.update(part)
    return h.hexdigest()


def _read_uncached_windows(filepath, block):
    k = ctypes.WinDLL('kernel32', use_last_error=True)
    k.CreateFileW.restype = ctypes.c_void_p
    k.CreateFileW.argtypes = [ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p]
    k.VirtualAlloc.restype = ctypes.c_void_p
    k.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_uint32]
    k.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32]
    k.ReadFile.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p]
    k.CloseHandle.argtypes = [ctypes.c_void_p]
    GENERIC_READ, FILE_SHARE_READ, OPEN_EXISTING = 0x80000000, 1, 3
    UNBUFFERED, SEQUENTIAL_SCAN = 0x20000000, 0x08000000                                       # FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN
    h = k.CreateFileW(filepath, GENERIC_READ, FILE_SHARE_READ, None, OPEN_EXISTING, UNBUFFERED | SEQUENTIAL_SCAN, None)
    if h is None or h == ctypes.c_void_p(-1).value: raise ctypes.WinError(ctypes.get_last_error())
    mem = k.VirtualAlloc(None, block, 0x3000, 0x04)                                      # MEM_COMMIT|MEM_RESERVE, PAGE_READWRITE: page-aligned
    if not mem: k.CloseHandle(h); raise ctypes.WinError(ctypes.get_last_error())
    try:
        view = memoryview((ctypes.c_char * block).from_address(mem)).cast('B')
        sha, spent, bytes_read = hashlib.sha256(), 0.0, ctypes.c_uint32(0)
        while True:
            t = time.perf_counter()
            ok = k.ReadFile(h, mem, block, ctypes.byref(bytes_read), None)
            spent += time.perf_counter() - t                                             # only the read counts toward the time; hashing is left out
            if not ok: raise ctypes.WinError(ctypes.get_last_error())
            if bytes_read.value == 0: break
            sha.update(view[:bytes_read.value])
        view.release()
        return sha.hexdigest(), spent
    finally:
        k.VirtualFree(mem, 0, 0x8000); k.CloseHandle(h)


def _read_uncached_linux(filepath, block):
    if not hasattr(os, 'O_DIRECT'): raise OSError('O_DIRECT is not available on this system')
    fd = os.open(filepath, os.O_RDONLY | os.O_DIRECT)
    buf = mmap.mmap(-1, block)                                                           # anonymous = page-aligned
    try:
        sha, spent = hashlib.sha256(), 0.0
        while True:
            t = time.perf_counter(); n = os.readv(fd, [buf]); spent += time.perf_counter() - t
            if n == 0: break
            sha.update(memoryview(buf)[:n])
        return sha.hexdigest(), spent
    finally:
        buf.close(); os.close(fd)


def _read_uncached(filepath, block):
    """read the whole file bypassing the system cache; returns (sha256 hex of what was read, seconds of reading only).
    Raises OSError when it cannot be done (another system, a filesystem that refuses): the caller falls back to a plain read."""
    if os.name == 'nt': return _read_uncached_windows(filepath, block)
    if sys.platform.startswith('linux'): return _read_uncached_linux(filepath, block)
    raise OSError('unbuffered reads are not implemented for this system')


def _file_size(size_mb):
    """size in bytes of the test file: always a multiple of ALIGNMENT (uncached reads require it)"""
    return max(1, int(size_mb)) * MB // ALIGNMENT * ALIGNMENT


MEMORY_FILESYSTEMS = ('tmpfs', 'ramfs')     # filesystems held in RAM: a "disk" benchmark there measures the memory


def _read_mounts():
    """the mount table (Linux /proc/mounts); None where there is none"""
    try:
        with open('/proc/mounts', encoding='utf-8') as f: return f.read()
    except OSError: return None


def _filesystem_of(folder, mounts):
    """the filesystem type of the mount that holds the folder (the longest mount point above it), from a /proc/mounts text"""
    path, best = os.path.realpath(folder), (-1, None)
    for line in (mounts or '').splitlines():
        parts = line.split()
        if len(parts) < 3: continue
        point = re.sub(r'\\([0-7]{3})', lambda m: chr(int(m.group(1), 8)), parts[1])        # /proc/mounts escapes as \\040 (octal)
        inside = path == point or path.startswith(point.rstrip('/') + '/')
        if inside and len(point) >= best[0]: best = (len(point), parts[2])           # on the same point, the later mount covers
    return best[1]


def given_folder(folder, hint, home=None):
    """the folder a benchmark writes in is the one the caller gives: without it, an error with this hint. A missing folder is created
    (with its parents) and kept. Returns the folder as the output shows it (the user folder as ~)"""
    if not folder: raise Error('missing --folder', hint)
    shown = common.sanitize(str(folder), home=home)
    if os.path.exists(folder) and not os.path.isdir(folder): raise Error(f'not a folder: {shown}', 'pass a folder, not a file: --folder <folder>')
    try:
        os.makedirs(folder, exist_ok=True)
    except OSError as e:
        raise Error(f'could not create the folder: {e.strerror or e}', 'choose a writable path for --folder <folder>') from None
    return shown


SCRATCH_START = 'hw-ai-probe-'


def scratch_prefix(pid=None):
    """how the name of every temporary file or folder that a benchmark makes in the folder given starts: it says which process made it"""
    return f'{SCRATCH_START}{pid or os.getpid()}-'


def remove_scratch(folder, pid):
    """removes what the benchmark of that process, now ended, left in the folder"""
    try: names = [n for n in os.listdir(folder) if n.startswith(scratch_prefix(pid))]
    except OSError: return
    for path in (os.path.join(folder, n) for n in names):
        try: shutil.rmtree(path) if os.path.isdir(path) else os.remove(path)
        except OSError: pass


def disk(folder, size_mb=DEFAULT_FILE_MB, reader=_file_hash, home=None, uncached=_read_uncached, mounts=_read_mounts):
    """write (with fsync) and read a temporary file of size_mb inside folder; MB/s = 1e6 bytes per second; the file is deleted.
    A missing folder is created (with its parents) and kept, as --file does; only the temporary file is removed.
    The read bypasses the system cache (uncached(path, block) -> (hash, seconds)); if that fails, it falls back to a plain read
    (reader(path, block) -> hash) and says so in the note"""
    shown = given_folder(folder, 'pass the folder to test: hw-ai-probe run benchmark disk --folder <folder>', home)
    lit, t0 = screen.state(), time.perf_counter(); total = _file_size(size_mb); chunk = os.urandom(min(DISK_CHUNK, total)); filepath = None
    try:
        fd, filepath = tempfile.mkstemp(prefix=scratch_prefix() + 'bench-', suffix='.tmp', dir=folder)   # a folder it cannot write fails here
        parts = [chunk[:min(len(chunk), total - start)] for start in range(0, total, len(chunk))]   # what is written, in order
        t_start = time.perf_counter()
        with os.fdopen(fd, 'wb', buffering=0) as f:
            for part in parts: f.write(part)
            os.fsync(f.fileno())
        write_s = time.perf_counter() - t_start          # the write alone: the hash below would halve it on a slow CPU
        h = hashlib.sha256()
        for part in parts: h.update(part)
        mode, reason = 'unbuffered', None
        try:
            read_hash, read_s = uncached(filepath, DISK_CHUNK)
        except OSError as e:
            mode, reason = 'buffered', e.strerror or str(e)
            t_start = time.perf_counter(); _read_discarding(filepath, DISK_CHUNK); read_s = time.perf_counter() - t_start
            read_hash = reader(filepath, DISK_CHUNK)
        same = read_hash == h.hexdigest()
    except OSError as e:
        raise Error(f'could not use the folder {shown}: {e.strerror or e}', 'choose a folder with free space and write permission') from None
    finally:
        try:
            if filepath: os.remove(filepath)
        except OSError: pass
    note = ('the read bypassed the operating system cache (unbuffered, sector-aligned), so it reflects the disk itself' if mode == 'unbuffered'
            else f'could not read without the cache ({reason}); the read may be served from the operating system cache, so it can show more than the disk itself')
    fs = _filesystem_of(folder, mounts())
    if fs in MEMORY_FILESYSTEMS:
        note = f'the folder is on {fs}, a filesystem held in memory: this measures the RAM, not a disk; pass a folder on the disk to test'
    return {'benchmark': 'disk', 'device': 'disk', 'folder': shown,
            'result': {'write_mb_s': round(total / 1e6 / write_s, 1), 'read_mb_s': round(total / 1e6 / max(read_s, 1e-9), 1),
                       'file_mb': total // MB, 'read_mode': mode},
            'screen_state': screen.over(lit, screen.state()), 'elapsed_s': round(time.perf_counter() - t0, 3), 'checked': same,
            'check': f'sha256 of the data read back equals sha256 of the data written ({total // MB} MB)' if same
                     else 'mismatch: sha256 of the data read back differs from the data written',
            'note': note}
