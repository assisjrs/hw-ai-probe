"""The processes that hold the most memory (processes.read and get processes). FAKE system data here: the Windows table is built byte by
byte at the offsets of the 64-bit SYSTEM_PROCESS_INFORMATION, so that a field in the wrong place is noticed on any system."""
import ctypes, io, json, struct

import pytest

from hw_ai_probe import __main__ as main, contract, processes

MB = 1048576
ENTRY_SIZE = 256
ROWS = [{'name': n, 'pid': p, 'commit_used_mb': c, 'peak_commit_used_mb': c, 'memory_used_mb': 10, 'peak_memory_used_mb': 20}
        for n, p, c in (('a.exe', 1, 300), ('b.exe', 2, 200), ('c.exe', 3, 100))]


def windows_table(entries):
    """(the buffer, what must stay alive with it) of [(pid, name, commit, peak commit, RAM, peak RAM)], sizes in bytes"""
    buffer, names = ctypes.create_string_buffer(ENTRY_SIZE * len(entries)), []
    for i, (pid, name, commit, peak_commit, ram, peak_ram) in enumerate(entries):
        def put(offset, fmt, value): struct.pack_into(fmt, buffer, i * ENTRY_SIZE + offset, value)
        put(0, '<I', ENTRY_SIZE if i < len(entries) - 1 else 0); put(80, '<Q', pid)
        if name:
            text = name.encode('utf-16-le'); names.append(ctypes.create_string_buffer(text + b'XX'))       # not ended by zero: the length counts
            put(56, '<H', len(text)); put(64, '<Q', ctypes.addressof(names[-1]))
        for offset, value in ((136, peak_ram), (144, ram), (184, commit), (192, peak_commit)): put(offset, '<Q', value)
    return buffer, names


@pytest.mark.skipif(ctypes.sizeof(ctypes.c_void_p) != 8, reason='the offsets are the 64-bit ones')
def test_the_windows_table_gives_every_process_without_opening_it():
    """opening each process failed for 182 of 396 without elevation, among them the ones that may hold the most"""
    buffer, names = windows_table([(0, None, 0, 0, 8192, 8192), (4, 'System', 2 * MB, 3 * MB, MB, 5 * MB), (77, 'café.exe', 900 * MB, 1200 * MB, 50 * MB, 700 * MB)])
    assert processes.from_windows_table(buffer) == [
        {'name': 'System', 'pid': 4, 'commit_used_mb': 2, 'peak_commit_used_mb': 3, 'memory_used_mb': 1, 'peak_memory_used_mb': 5},
        {'name': 'café.exe', 'pid': 77, 'commit_used_mb': 900, 'peak_commit_used_mb': 1200, 'memory_used_mb': 50, 'peak_memory_used_mb': 700}]


def linux_proc(root, pid, name, extra='VmHWM:\t  204800 kB\nVmRSS:\t  102400 kB\n'):
    (root / str(pid)).mkdir(); (root / str(pid) / 'status').write_text(f'Name:\t{name}\nUmask:\t0022\n{extra}', encoding='utf-8')


def test_linux_gives_the_ram_and_leaves_the_commit_unknown(tmp_path):
    linux_proc(tmp_path, 10, 'python3'); linux_proc(tmp_path, 11, 'kthreadd', '')      # a kernel thread holds no memory of its own
    linux_proc(tmp_path, 12, 'Web: Content'); (tmp_path / 'self').mkdir(); (tmp_path / '13').mkdir()       # 13 ended meanwhile
    rows = sorted(processes.from_proc(str(tmp_path)), key=lambda r: r['pid'])
    assert rows == [{'name': n, 'pid': p, 'commit_used_mb': None, 'peak_commit_used_mb': None, 'memory_used_mb': 100, 'peak_memory_used_mb': 200}
                    for n, p in (('python3', 10), ('Web: Content', 12))]


def test_the_biggest_comes_first_by_commit_and_by_ram_where_there_is_none():
    """a program can hold gigabytes of commit with little RAM: ordered by the RAM, the one to close would be far down"""
    def row(pid, commit, ram): return {**ROWS[0], 'pid': pid, 'commit_used_mb': commit, 'memory_used_mb': ram}
    assert [r['pid'] for r in processes.read(rows=[row(1, 100, 900), row(2, 8000, 50), row(3, 100, 950)])] == [2, 3, 1]
    assert [r['pid'] for r in processes.read(rows=[row(1, None, 10), row(2, None, 90)])] == [2, 1]


def test_a_name_never_shows_the_user(monkeypatch):
    monkeypatch.setenv('USERNAME', 'marianne'); monkeypatch.setenv('USER', 'marianne')
    assert processes.read(rows=[{**ROWS[0], 'name': 'backup-marianne.exe'}])[0]['name'] == 'backup-<user>.exe'


def run(*args):
    out = io.StringIO(); code = main.console().run(['get', 'processes', *args, '-o', 'json'], output=out); return code, json.loads(out.getvalue())


def test_the_command_shows_the_biggest_or_the_ones_asked_for(monkeypatch):
    monkeypatch.setattr(processes, 'read', lambda: [dict(r) for r in ROWS])
    code, rows = run(); assert code == 0 and rows == ROWS and contract.validate(rows, 'get processes') == []
    assert [r['pid'] for r in run('--limit', '2')[1]] == [1, 2] and [r['pid'] for r in run('3')[1]] == [3]
    many = [{**ROWS[0], 'pid': i} for i in range(1, 400)]; monkeypatch.setattr(processes, 'read', lambda: many)
    assert len(run()[1]) == 10


def test_the_command_refuses_what_it_cannot_answer(monkeypatch):
    monkeypatch.setattr(processes, 'read', lambda: [dict(r) for r in ROWS])
    for args in (('99',), ('chrome',), ('--limit', '0'), ('3', '--limit', '1')):
        code, d = run(*args); assert code == 2 and d['error'] and d['hint'], args
    monkeypatch.setattr(processes, 'read', lambda: [])                       # macOS, or a /proc that is not there: not "nobody uses memory"
    code, d = run(); assert code == 2 and d['hint']


class FakeKernel32:
    """the process table of Windows with one process, 7, child of 4. As ctypes does, a function refuses a structure that is not of the
    type declared last for it"""
    def __init__(self, meanwhile):
        def function(answer):
            def call(*args): return answer(call, *args)
            call.argtypes = None; return call
        def snapshot(this, flags, pid): meanwhile(); return 1
        def first(this, handle, entry):
            if this.argtypes[1]._type_ is not type(entry._obj): raise ctypes.ArgumentError('expected LP_PE instance instead of pointer to PE')
            entry._obj.th32ProcessID, entry._obj.th32ParentProcessID = 7, 4; return 1
        self.CreateToolhelp32Snapshot, self.Process32FirstW = function(snapshot), function(first)
        self.Process32NextW, self.CloseHandle = function(lambda this, handle, entry: 0), function(lambda this, handle: 1)


def test_two_threads_read_the_windows_process_table_at_the_same_time(monkeypatch):
    """the reader of the memory of a program and whoever ends it at its time limit: the types that one declared replaced those of the
    other, the reading failed and the children of the program stayed alive. The second reading happens in the middle of the first"""
    pending = [lambda: seen.append(processes._parents_windows())]; seen = []
    def meanwhile(): pending and pending.pop()()
    shared = type('windll', (), {'kernel32': FakeKernel32(meanwhile)})
    monkeypatch.setattr(ctypes, 'windll', shared, raising=False)
    monkeypatch.setattr(ctypes, 'WinDLL', lambda name, **kw: FakeKernel32(meanwhile), raising=False)
    assert processes._parents_windows() == {7: 4} and seen == [{7: 4}]
