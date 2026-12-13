"""The library never touches the network: no module of the library imports anything network-related.
Models and test files arrive by path, from the caller; the library never downloads anything."""
import ast, os

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'hw_ai_probe')
NETWORK = ('socket', 'ssl', 'http', 'urllib', 'requests', 'httpx', 'aiohttp', 'ftplib', 'smtplib', 'poplib', 'imaplib', 'telnetlib',
        'xmlrpc', 'websocket', 'websockets', 'paramiko', 'huggingface_hub')


def imported(path):
    tree = ast.parse(open(path, encoding='utf-8').read())
    for n in ast.walk(tree):
        if isinstance(n, ast.Import): yield from (a.name.split('.')[0] for a in n.names)
        elif isinstance(n, ast.ImportFrom) and n.module and not n.level: yield n.module.split('.')[0]
        elif isinstance(n, ast.Call) and getattr(n.func, 'id', '') == '__import__' and n.args and isinstance(n.args[0], ast.Constant):
            yield str(n.args[0].value).split('.')[0]


def test_no_library_module_imports_network():
    findings = {os.path.relpath(os.path.join(d, f), ROOT): sorted(set(imported(os.path.join(d, f))) & set(NETWORK))
               for d, _, fs in os.walk(ROOT) for f in fs if f.endswith('.py')}
    assert not {a: r for a, r in findings.items() if r}, findings


def test_the_guard_catches_a_network_import(tmp_path):
    path = tmp_path / 'x.py'; path.write_text('import json\nfrom urllib.request import urlopen\nm = __import__("socket")\n', encoding='utf-8')
    assert sorted(set(imported(str(path))) & set(NETWORK)) == ['socket', 'urllib']
