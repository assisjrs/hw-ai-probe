"""The temporary folder of a benchmark, removed at its end. On Windows a file that a process still holds cannot be removed, so the folder of
a process stuck inside a driver stays; the next benchmark removes it, once nobody can be using it (ADR-0039)."""
import contextlib, os, re, shutil, tempfile, time

from hw_ai_probe import benchmarks, sentinel

STALE_S = 24 * 3600             # a leftover younger than this stays: a child of the process that ended may still be working in it
OURS = re.compile(re.escape(benchmarks.SCRATCH_START) + r'(\d+)-')


def remove_stale(root):
    """removes from this folder what the library left there: only a name with the PID of a process that ended, and not changed for STALE_S.
    A PID that now belongs to another program only delays it. What cannot be removed stays for the next time"""
    try: names = [(n, OURS.match(n)) for n in os.listdir(root)]
    except OSError: return
    for name, ours in names:
        path = os.path.join(root, name)
        try:
            if ours and time.time() - os.lstat(path).st_mtime > STALE_S and not sentinel.process_alive(int(ours[1])):
                shutil.rmtree(path) if os.path.isdir(path) else os.remove(path)
        except (OSError, OverflowError): pass


@contextlib.contextmanager
def folder(root=None):
    """a new folder in the temporary folder of the system (or in root), with the PID of this process in its name"""
    root = root or tempfile.gettempdir(); remove_stale(root)
    with tempfile.TemporaryDirectory(prefix=benchmarks.scratch_prefix(), dir=root, ignore_cleanup_errors=True) as f: yield f
