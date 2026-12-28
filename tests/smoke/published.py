"""Are the files of the installed hw-ai-probe the ones that an index has for this version? A deployment asks it after the smoke test
(ADR-0032). It uses the network, so it stays out of the package (ADR-0045).

    python published.py pypi              the hw-ai-probe installed in this Python, against PyPI (or testpypi)

Exit code: 0 the same files, 1 different or it could not be checked."""
import argparse, csv, hashlib, io, json, sys, tempfile, zipfile
import urllib.error, urllib.request

from hw_ai_probe import smoke

INDEXES = {'pypi': ('PyPI', 'https://pypi.org'), 'testpypi': ('TestPyPI', 'https://test.pypi.org')}
NETWORK_TIMEOUT_S = 20


def fetch(url):
    with urllib.request.urlopen(url, timeout=NETWORK_TIMEOUT_S) as r: return r.read()


def published_files(host, version):
    """{path: sha256} of the files of the library inside the wheel that this index has for the version"""
    urls = json.loads(fetch(f'{host}/pypi/hw-ai-probe/{version}/json'))['urls']; wheel = next(u for u in urls if u['packagetype'] == 'bdist_wheel')
    data = fetch(wheel['url'])
    if hashlib.sha256(data).hexdigest() != wheel['digests']['sha256']: raise ValueError('the wheel arrived broken')
    with zipfile.ZipFile(io.BytesIO(data)) as z: record = z.read(next(n for n in z.namelist() if n.endswith('.dist-info/RECORD'))).decode()
    return {row[0]: row[1].removeprefix('sha256=') for row in csv.reader(io.StringIO(record)) if row and row[0].startswith(smoke.PACKAGE)}


def against_index(files, version, indexes=tuple(INDEXES)):
    """('same' | 'different' | 'not checked', explanation): are the installed files the ones published with this version number? A package built
    from the repository can have the same number and agree with its own record. files: [[path, sha256]]; the first index that has it counts"""
    reasons = []
    for name, host in (INDEXES[i] for i in indexes):
        try: theirs = published_files(host, version)
        except urllib.error.HTTPError as e: reasons.append(f'{name} does not have {version}' if e.code == 404 else f'{name} answered {e.code}'); continue
        except Exception as e: reasons.append(f'{name}: {type(e).__name__}: {e}'); continue       # no network, a proxy page, a broken download
        ours = dict(files); wrong = sorted(n for n in ours.keys() | theirs.keys() if ours.get(n) != theirs.get(n))
        if not wrong: return 'same', f'the same files as {name}'
        return 'different', f'{len(wrong)} files differ from {name}: {", ".join(wrong[:5])}{"…" if len(wrong) > 5 else ""}'
    return 'not checked', '; '.join(reasons)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument('index', choices=INDEXES); o = p.parse_args(argv)
    with tempfile.TemporaryDirectory(prefix='hw-ai-probe-published-') as work:
        lib = smoke.Library(sys.executable, work); state, text = against_index([[name, disk] for name, _, disk in lib.files if name.startswith(smoke.PACKAGE)], lib.version, (o.index,))
    print(f'{lib.version}: {state} ({text})'); return 0 if state == 'same' else 1


if __name__ == '__main__': sys.exit(main())
