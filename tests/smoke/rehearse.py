"""Rehearsal of a version on this machine, before it goes to TestPyPI: builds the package from a commit, runs the suite and runs the smoke test on
what was installed. Everything it makes (a clone, the environments, the temporary files) lives in one folder, which it removes at the end,
also when a step fails or it is interrupted. Only the folder of --keep stays: the wheel, the output of each step and report.json.

    python tests/smoke/rehearse.py --keep <folder>                         the commit this repository is at
    python tests/smoke/rehearse.py --keep <folder> --ref v0.6.0 --heavy    another commit, and every benchmark on every chip (chips idle)
    python tests/smoke/rehearse.py --keep <folder> --config <config.json>  the runtimes that the heavy benchmarks use (never changed)

It installs pytest, numpy and build from PyPI, in its own environments. Exit code: 0 all passed and nothing was left, 1 otherwise."""
import argparse, json, os, pathlib, shutil, signal, stat, subprocess, sys, tempfile, time

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from hw_ai_probe import benchmarks, processes, sentinel, temporary                       # noqa: E402

STEP_TIMEOUT_S = 3600
CLEAN_WAIT_S = 20               # a process that was just ended takes a moment to let go of its files
PYTHON = 'Scripts/python.exe' if os.name == 'nt' else 'bin/python'


def remove(folder, wait_s=CLEAN_WAIT_S):
    """removes the folder, trying again while something holds it; gives whether it is gone"""
    def writable(function, path, _):                                  # git makes its objects read-only, and Windows does not remove those
        try: os.chmod(path, stat.S_IWRITE); function(path)
        except OSError: pass
    limit = time.monotonic() + wait_s
    while os.path.lexists(folder):
        shutil.rmtree(folder, onerror=writable)
        if os.path.lexists(folder) and time.monotonic() > limit: return False
        if os.path.lexists(folder): time.sleep(.5)
    return True


def steps(work, keep, ref, heavy, config):
    """[(name, command, folder it runs in)], in order; each one needs the ones before it"""
    clone, wheels = work / 'clone', work / 'wheel'; built, installed = work / 'suite' / PYTHON, work / 'installed' / PYTHON
    smoke = [sys.executable, '-I', ROOT / 'hw_ai_probe/smoke.py', '--python', installed, '--file', keep / 'smoke.json', *(['--heavy'] if heavy else []), *(['--config', config] if config else [])]
    return [('clone', ['git', 'clone', '-q', '--no-hardlinks', ROOT, clone], work), ('checkout', ['git', 'checkout', '-q', ref], clone),
            ('environments', [sys.executable, '-c', 'import sys, venv; [venv.create(p, with_pip=True) for p in sys.argv[1:]]', work / 'suite', work / 'installed'], work),
            ('tools', [built, '-m', 'pip', 'install', '-q', 'build', 'pytest', 'numpy'], work),
            ('build', [built, '-m', 'build', '-q', '--wheel', '--outdir', wheels, clone], work),
            ('install', [installed, '-m', 'pip', 'install', '-q', '--no-index', '--find-links', wheels, 'hw-ai-probe'], work),
            ('suite', [built, '-m', 'pytest', 'tests', '-q', '-rs', '-p', 'no:cacheprovider'], clone), ('smoke', smoke, work)]


def run_step(name, command, cwd, keep, env):
    """the exit code of a step; its output goes to <keep>/<name>.log. Interrupted or past its time, its whole tree is ended"""
    since = time.time()
    with open(keep / f'{name}.log', 'wb') as log:
        p = subprocess.Popen([str(c) for c in command], cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                             **({} if os.name == 'nt' else {'start_new_session': True}))
        try: return p.wait(STEP_TIMEOUT_S)
        except subprocess.TimeoutExpired: processes.end_tree(p.pid, since); return sentinel.TIMEOUT_EXIT_CODE
        except BaseException: processes.end_tree(p.pid, since); raise


def rehearse(keep, plan, root=None):
    """runs plan(work folder) step by step up to the first that fails; gives the report, already written to <keep>/report.json"""
    keep = pathlib.Path(keep).resolve(); keep.mkdir(parents=True, exist_ok=True); root = root or tempfile.gettempdir(); temporary.remove_stale(root)
    work = pathlib.Path(tempfile.mkdtemp(prefix=benchmarks.scratch_prefix() + 'rehearsal-', dir=root)); report = {'passed': False, 'steps': {}}
    try:
        temp = work / 'temp'; temp.mkdir()
        env = {**{k: v for k, v in os.environ.items() if not k.startswith(('PYTHON', 'HW_AI_PROBE'))}, 'PYTHONUTF8': '1', **dict.fromkeys(('TMPDIR', 'TEMP', 'TMP'), str(temp))}
        for name, command, cwd in plan(work):
            print(f'{name}...', flush=True); report['steps'][name] = code = run_step(name, command, cwd, keep, env)
            if code: print(f'{name} failed with exit code {code}: see {name}.log'); break
        else: report['passed'] = True
        for wheel in (work / 'wheel').glob('*.whl'): shutil.copy2(wheel, keep)
    finally:
        report['cleaned'] = remove(work)
        if not report['cleaned']: print(f'still in use, remove it by hand: {work}')
        (keep / 'report.json').write_text(json.dumps(report, indent=1) + '\n', encoding='utf-8')
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--keep', required=True, help='the folder for the wheel, the logs and the report'); p.add_argument('--ref', help='the commit, tag or branch (default: the current commit)')
    p.add_argument('--heavy', action='store_true', help='every benchmark on every chip too'); p.add_argument('--config', type=os.path.abspath, help='a hw-ai-probe config.json to copy')
    o = p.parse_args(argv)
    def stop(*_): raise KeyboardInterrupt
    for name in ('SIGTERM', 'SIGBREAK'):
        if hasattr(signal, name): signal.signal(getattr(signal, name), stop)
    ref = subprocess.run(['git', 'rev-parse', '--verify', f'{o.ref or "HEAD"}^{{commit}}'], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    keep = pathlib.Path(o.keep).resolve()
    try: r = rehearse(keep, lambda work: steps(work, keep, ref, o.heavy, o.config))
    except KeyboardInterrupt: print('interrupted'); return 1
    print(json.dumps(r)); return 0 if r['passed'] and r['cleaned'] else 1


if __name__ == '__main__': sys.exit(main())
