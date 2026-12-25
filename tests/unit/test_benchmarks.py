"""Quick memory and disk benchmarks, standard library only, always with an automatic check."""
import hashlib, os, sys, time

import pytest

from hw_ai_probe import benchmarks
from hw_ai_probe.console import Error

KEYS = {'benchmark', 'device', 'result', 'elapsed_s', 'checked', 'check'}


def test_memory_returns_the_format_and_checks_the_hash():
    r = benchmarks.memory(size_mb=4, target_time_s=0.05)
    assert KEYS <= set(r) and r['benchmark'] == 'memory' and r['device'] == 'memory' and set(r['result']) >= {'copy_gb_s'}
    assert r['checked'] is True and 'sha256' in r['check'] and r['elapsed_s'] > 0
    assert r['result']['copy_gb_s'] > 0 and r['result']['read_write_gb_s'] == pytest.approx(2 * r['result']['copy_gb_s'], rel=0.01)
    assert r['result']['block_mb'] == 4 and r['result']['repetition_count'] >= 3


def test_memory_catches_a_copy_that_did_not_happen():
    r = benchmarks.memory(size_mb=1, target_time_s=0.01, copy_fn=lambda dst, src, threads: None)
    assert r['checked'] is False and 'mismatch' in r['check']


def test_memory_out_of_memory_becomes_an_error_with_a_hint(monkeypatch):
    with pytest.raises(Error) as e: benchmarks.memory(size_mb=10 ** 9, available_mb=lambda: None)     # free memory unknown: the allocation fails
    assert e.value.message.startswith('not enough memory') and '--size-mb' in e.value.hint


def test_disk_writes_reads_checks_and_deletes(tmp_path):
    r = benchmarks.disk(str(tmp_path), size_mb=4, mounts=lambda: None)
    assert KEYS <= set(r) and r['benchmark'] == 'disk' and r['device'] == 'disk' and set(r['result']) >= {'write_mb_s'}
    assert r['checked'] is True and 'sha256' in r['check'] and r['result']['write_mb_s'] > 0 and r['result']['read_mb_s'] > 0
    assert r['result']['file_mb'] == 4 and os.listdir(tmp_path) == []                      # the temporary file was deleted


def test_disk_catches_an_uncached_read_differing_from_the_write_and_still_deletes(tmp_path):
    r = benchmarks.disk(str(tmp_path), size_mb=1, uncached=lambda filepath, block: ('0' * 64, 0.1), mounts=lambda: None)
    assert r['checked'] is False and 'mismatch' in r['check'] and os.listdir(tmp_path) == []


def test_disk_asks_for_the_folder_and_never_chooses_one():
    with pytest.raises(Error) as e: benchmarks.disk(None)
    assert '--folder' in e.value.hint


def test_disk_creates_a_missing_folder_and_runs_in_it(tmp_path):
    """a --folder that does not exist yet (even several levels) is created, like --file does; it used to fail with 'folder not found'"""
    folder = tmp_path / 'new' / 'nested'
    r = benchmarks.disk(str(folder), size_mb=1)
    assert r['checked'] is True and folder.is_dir() and os.listdir(folder) == []         # created, used and left without the temporary file


def test_disk_explains_when_the_folder_cannot_be_created(tmp_path):
    """a path that cannot become a folder (here, one under an existing file) is an error with a hint, not a traceback; the file
    itself given as the folder says it is not a folder"""
    blocker = tmp_path / 'a_file'; blocker.write_text('x')
    with pytest.raises(Error) as e: benchmarks.disk(str(blocker / 'sub'))
    assert 'could not create the folder' in e.value.message and '--folder' in e.value.hint
    with pytest.raises(Error) as e: benchmarks.disk(str(blocker))
    assert e.value.message.startswith('not a folder: ')


def test_disk_in_a_folder_it_cannot_write_is_an_error_not_a_crash(tmp_path, monkeypatch):
    """--folder / (no write permission) or /proc ended in a raw PermissionError with exit 1: creating the test file was outside the
    error handling. It is the same error as any other folder problem; a file given as folder says it is not a folder"""
    def refuse(**kw): raise PermissionError(13, 'Permission denied')
    monkeypatch.setattr(benchmarks.tempfile, 'mkstemp', refuse)
    with pytest.raises(Error) as e: benchmarks.disk(str(tmp_path), size_mb=1)
    from hw_ai_probe.inventory import common
    assert e.value.message == f'could not use the folder {common.sanitize(str(tmp_path))}: Permission denied' and 'write permission' in e.value.hint
    plain = tmp_path / 'plain.txt'; plain.write_text('')
    with pytest.raises(Error) as e: benchmarks.disk(str(plain), size_mb=1)
    assert e.value.message.startswith('not a folder: ') and e.value.message.endswith('plain.txt')


@pytest.mark.skipif(sys.platform == 'win32', reason='a mount table (/proc/mounts) exists only on Linux')
def test_disk_in_a_folder_held_in_memory_says_it_measured_the_ram(tmp_path):
    """/tmp on tmpfs gave reads of 2.8 GB/s with the note 'it reflects the disk itself': there is no disk there. A folder on a
    filesystem held in memory (tmpfs, ramfs) gets a note that says so; the mount that holds the folder is the longest one above it"""
    mounts = (f'/dev/sda2 / ext4 rw 0 0\ntmpfs {tmp_path.parent} tmpfs rw 0 0\n'
              f'/dev/sdb1 {tmp_path}/disk\\040x ext4 rw 0 0\n')
    (tmp_path / 'disk x').mkdir()
    r = benchmarks.disk(str(tmp_path), size_mb=1, mounts=lambda: mounts)
    assert r['checked'] is True and 'tmpfs' in r['note'] and 'RAM' in r['note'] and 'reflects the disk' not in r['note']
    r = benchmarks.disk(str(tmp_path / 'disk x'), size_mb=1, mounts=lambda: mounts)
    assert 'RAM' not in r['note']
    assert 'RAM' not in benchmarks.disk(str(tmp_path), size_mb=1, mounts=lambda: None)['note']     # no mount table: nothing to say


@pytest.mark.skipif(sys.platform == 'win32', reason='a mount table (/proc/mounts) exists only on Linux')
def test_the_last_mount_on_a_point_is_the_one_that_holds_the_folder():
    """two mounts on the same point: the later one in /proc/mounts covers the earlier (a tmpfs over a disk, or a disk over a tmpfs);
    escaped characters in a mount point (\\040 space, \\011 tab, \\134 backslash) are decoded"""
    assert benchmarks._filesystem_of('/data/x', '/dev/sda1 / ext4 rw 0 0\n/dev/sdb1 /data ext4 rw 0 0\ntmpfs /data tmpfs rw 0 0\n') == 'tmpfs'
    assert benchmarks._filesystem_of('/data/x', '/dev/sda1 / ext4 rw 0 0\ntmpfs /data tmpfs rw 0 0\n/dev/sdb1 /data ext4 rw 0 0\n') == 'ext4'
    assert benchmarks._filesystem_of('/m n\tb\\c/x', '/dev/sda1 / ext4 rw 0 0\ntmpfs /m\\040n\\011b\\134c tmpfs rw 0 0\n') == 'tmpfs'


def test_disk_does_not_show_the_user_folder(tmp_path):
    r = benchmarks.disk(str(tmp_path), size_mb=1, home=str(tmp_path.parent))
    assert r['folder'].startswith('~')


# ---------------- memory in several threads ----------------
def test_slices_cover_every_byte_once_even_with_uneven_size():
    for n, k in ((1003, 7), (10, 3), (5, 8), (0, 4), (1048576, 8), (7, 1)):
        slices = benchmarks._slices(n, k)
        assert len(slices) <= k and (len(slices) >= 1 or n == 0)
        pos = 0
        for start, end in slices:
            assert start == pos and end > start; pos = end                                     # contiguous, no gap or overlap
        assert pos == n


def test_threaded_copy_reproduces_the_block_and_copies_each_byte_once(monkeypatch):
    n = 1003 * 1024 + 17                                                                   # a size that does not divide evenly by the threads
    origin = os.urandom(n); destination = bytearray(n); calls = []
    real = benchmarks.ctypes.memmove

    def spy(dst, src, size): calls.append((dst, size)); return real(dst, src, size)
    benchmarks._copy_in_threads(destination, origin, 7, move=spy)
    assert bytes(destination) == origin and len(calls) == 7 and sum(t for _, t in calls) == n
    base = min(d for d, _ in calls)
    ranges = sorted((d - base, d - base + t) for d, t in calls)
    assert all(a[1] == b[0] for a, b in zip(ranges, ranges[1:]))                           # no overlap or gap


def test_a_block_that_does_not_fit_in_the_free_memory_is_refused_before_allocating(monkeypatch):
    """the block is allocated twice (origin and destination): on Linux a block bigger than the free memory was not refused (the
    system lends RAM it does not have) and sent the machine into swap. It is checked against the free memory before allocating"""
    monkeypatch.setattr(benchmarks.os, 'urandom', lambda n: pytest.fail('it allocated before checking the free memory'))
    with pytest.raises(Error) as e: benchmarks.memory(size_mb=3000, available_mb=lambda: 4000)
    assert e.value.message == 'a 3000 MB block needs about 6000 MB of free memory; 4000 MB are free'
    assert e.value.hint == 'use a smaller block: --size-mb 1500 or less'
    monkeypatch.undo()
    assert benchmarks.memory(size_mb=2, target_time_s=0.01, available_mb=lambda: 4000)['checked'] is True
    for size in (None, 2):                                                    # nothing left is not unknown
        with pytest.raises(Error): benchmarks.memory(size_mb=size, target_time_s=0.01, available_mb=lambda: 0)
    assert benchmarks.memory(size_mb=2, target_time_s=0.01, available_mb=lambda: None)['checked'] is True    # unknown: it tries


def test_the_disk_write_time_does_not_count_the_hash(tmp_path, monkeypatch):
    """the sha256 of the data was computed inside the timed write: on a slow CPU (360 MB/s of sha256) it halved the write speed of an
    SSD. The hash is computed apart; here a hash that takes 1 s per block would make the 4 MB write take over 1 s if it were counted
    (any disk writes 4 MB with fsync well under that)"""
    import hashlib
    real = hashlib.sha256
    class Slow:
        def __init__(self, *a): self.h = real(*a)
        def update(self, data): time.sleep(1.0); self.h.update(data)
        def hexdigest(self): return self.h.hexdigest()
    monkeypatch.setattr(benchmarks.hashlib, 'sha256', Slow)
    r = benchmarks.disk(str(tmp_path), size_mb=4, mounts=lambda: None)
    assert r['checked'] is True and r['result']['file_mb'] * benchmarks.MB / 1e6 / r['result']['write_mb_s'] < 1.0


def test_the_ram_block_follows_the_cpu_cache_of_the_machine():
    """a block that, with its copy, still fits near the CPU cache measures the cache and the cost of each copy, not the RAM (here, L3 of
    4 MB: 8 MB gave 7.4 GB/s, from 32 MB on 9-10 GB/s). The limit is CACHE_FACTOR times the largest cache of the machine running it, so
    it changes from one machine to another: the default block grows to it (within the free memory), and a smaller block gets a note"""
    f, share = benchmarks.CACHE_FACTOR, benchmarks.FREE_MEMORY_SHARE
    assert benchmarks.ram_block(None, cache_mb=4, available_mb=None) == (benchmarks.DEFAULT_BLOCK_MB, 4 * f)
    assert benchmarks.ram_block(None, cache_mb=96, available_mb=None) == (96 * f, 96 * f)               # a big L3: the default grows
    assert benchmarks.ram_block(None, cache_mb=96, available_mb=1000) == (int(1000 * share / 2), 96 * f)  # but fits the free memory
    assert benchmarks.ram_block(16, cache_mb=4, available_mb=None) == (16, 4 * f)                       # the caller's block is kept
    assert benchmarks.ram_block(None, cache_mb=None, available_mb=None) == (benchmarks.DEFAULT_BLOCK_MB, benchmarks.RAM_BLOCK_MB)
    assert benchmarks.ram_block(None, cache_mb=504, available_mb=None) == (benchmarks.MAX_DEFAULT_BLOCK_MB, 504 * f)   # quick: a ceiling
    small = benchmarks.memory(size_mb=2, target_time_s=0.01, available_mb=lambda: None, cache_mb=lambda: 4)
    assert f'under the {4 * f} MB' in small['note'] and 'CPU cache' in small['note'] and '4 MB' in small['note']
    assert f'--size-mb {4 * f} or more' in small['note']
    assert 'note' not in benchmarks.memory(size_mb=4 * f, target_time_s=0.01, available_mb=lambda: None, cache_mb=lambda: 4)


def test_memory_uses_the_requested_threads_and_returns_them_in_the_result():
    r = benchmarks.memory(size_mb=2, target_time_s=0.01, threads=3)
    assert r['checked'] is True and r['result']['thread_count'] == 3


def test_memory_default_threads_is_the_lesser_of_cpus_and_the_cap(monkeypatch):
    monkeypatch.setattr(benchmarks.os, 'cpu_count', lambda: 64)
    assert benchmarks._default_threads() == benchmarks.MAX_THREADS
    monkeypatch.setattr(benchmarks.os, 'cpu_count', lambda: 2)
    assert benchmarks._default_threads() == 2
    monkeypatch.setattr(benchmarks.os, 'cpu_count', lambda: None)
    assert benchmarks._default_threads() == 1


def test_memory_passes_threads_to_the_injected_copier_and_catches_a_bad_copy():
    seen_threads = []

    def bad_copier(dst, src, threads): seen_threads.append(threads); dst[:1] = b'\x00' if src[:1] != b'\x00' else b'\x01'
    r = benchmarks.memory(size_mb=1, target_time_s=0.01, threads=4, copy_fn=bad_copier)
    assert set(seen_threads) == {4} and r['checked'] is False and 'mismatch' in r['check']


# ---------------- disk without the system cache ----------------
def test_test_file_size_is_a_multiple_of_the_alignment():
    assert benchmarks.MB % benchmarks.ALIGNMENT == 0 and benchmarks.DISK_CHUNK % benchmarks.ALIGNMENT == 0
    for mb in (1, 3, 5, 256): assert benchmarks._file_size(mb) % benchmarks.ALIGNMENT == 0


def test_disk_uses_the_uncached_read_when_it_works_and_drops_the_cache_warning(tmp_path):
    sizes = []

    def uncached(filepath, block):
        sizes.append(os.path.getsize(filepath))
        return benchmarks._file_hash(filepath, block), 0.5
    r = benchmarks.disk(str(tmp_path), size_mb=3, uncached=uncached, mounts=lambda: None)
    assert r['checked'] is True and r['result']['read_mode'] == 'unbuffered' and sizes == [3 * benchmarks.MB]
    assert r['result']['read_mb_s'] == pytest.approx(3 * benchmarks.MB / 1e6 / 0.5, rel=0.01)       # time = the one returned by the read
    assert 'bypass' in r['note'] and 'may be served' not in r['note'] and os.listdir(tmp_path) == []


def test_disk_uncached_with_a_wrong_hash_fails_the_check_and_deletes(tmp_path):
    r = benchmarks.disk(str(tmp_path), size_mb=1, uncached=lambda filepath, block: (hashlib.sha256(b'x').hexdigest(), 0.1), mounts=lambda: None)
    assert r['checked'] is False and 'mismatch' in r['check'] and os.listdir(tmp_path) == []


@pytest.mark.parametrize('error', [OSError(22, 'Invalid argument'), PermissionError(13, 'denied'), OSError('not supported here')])
def test_disk_falls_back_to_a_plain_read_and_says_so_in_the_note(tmp_path, error):
    def refuses(filepath, block): raise error
    r = benchmarks.disk(str(tmp_path), size_mb=2, uncached=refuses, mounts=lambda: None)
    assert r['checked'] is True and r['result']['read_mode'] == 'buffered' and r['result']['read_mb_s'] > 0
    assert 'operating system cache' in r['note'] and 'could not' in r['note'] and os.listdir(tmp_path) == []


def test_disk_in_plain_mode_still_catches_a_read_differing_from_the_write(tmp_path):
    def refuses(filepath, block): raise OSError('no')
    r = benchmarks.disk(str(tmp_path), size_mb=1, uncached=refuses, reader=lambda filepath, block: hashlib.sha256(b'something else').hexdigest(), mounts=lambda: None)
    assert r['checked'] is False and 'mismatch' in r['check'] and os.listdir(tmp_path) == []


def test_the_memory_notes_and_hints_never_ask_for_what_does_not_fit(monkeypatch):
    """the default block cut by the free memory said 'use --size-mb 768 or more', a size the free-memory check refuses; with almost no
    free memory the block became 0 MB (0 GB/s, checked) and the refusal said '--size-mb 0 or less'"""
    cut = benchmarks.memory(target_time_s=0.01, available_mb=lambda: 100, cache_mb=lambda: 96, copy_fn=lambda d, o, t: None)
    assert cut['result']['block_mb'] == 37 and 'free memory' in cut['note'] and '--size-mb 768' not in cut['note']
    ceiling = benchmarks.ram_block(None, cache_mb=504, available_mb=None)[0]
    assert ceiling == benchmarks.MAX_DEFAULT_BLOCK_MB
    with pytest.raises(Error) as e: benchmarks.memory(target_time_s=0.01, available_mb=lambda: 2, cache_mb=lambda: 4)
    assert e.value.message == 'not enough free memory for the memory benchmark: 2 MB are free' and 'close' in e.value.hint
    with pytest.raises(Error) as e: benchmarks.memory(size_mb=8, available_mb=lambda: 2, cache_mb=lambda: 4)
    assert '0 or less' not in e.value.hint and 'close' in e.value.hint


def test_the_test_file_has_the_name_that_whoever_stops_the_benchmark_looks_for(tmp_path):
    """a killed process leaves its file: benchmark_process removes it by this name"""
    seen = []
    def read(path, block): seen.append(os.path.basename(path)); raise OSError('no')
    benchmarks.disk(str(tmp_path), size_mb=1, uncached=read)
    assert seen[0].startswith(benchmarks.scratch_prefix(os.getpid()))
