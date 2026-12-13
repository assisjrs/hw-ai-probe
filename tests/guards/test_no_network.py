"""A biblioteca não acessa a rede: nenhum módulo da lib importa nada de rede.
Modelos e arquivos de teste chegam por caminho, de quem chama; a lib nunca baixa nada."""
import ast, os

RAIZ = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'hw_ai_probe')
REDE = ('socket', 'ssl', 'http', 'urllib', 'requests', 'httpx', 'aiohttp', 'ftplib', 'smtplib', 'poplib', 'imaplib', 'telnetlib',
        'xmlrpc', 'websocket', 'websockets', 'paramiko', 'huggingface_hub')


def importados(arq):
    arv = ast.parse(open(arq, encoding='utf-8').read())
    for n in ast.walk(arv):
        if isinstance(n, ast.Import): yield from (a.name.split('.')[0] for a in n.names)
        elif isinstance(n, ast.ImportFrom) and n.module and not n.level: yield n.module.split('.')[0]
        elif isinstance(n, ast.Call) and getattr(n.func, 'id', '') == '__import__' and n.args and isinstance(n.args[0], ast.Constant):
            yield str(n.args[0].value).split('.')[0]


def test_nenhum_modulo_da_lib_importa_rede():
    achados = {os.path.relpath(os.path.join(d, f), RAIZ): sorted(set(importados(os.path.join(d, f))) & set(REDE))
               for d, _, fs in os.walk(RAIZ) for f in fs if f.endswith('.py')}
    assert not {a: r for a, r in achados.items() if r}, achados


def test_a_guarda_pega_import_de_rede(tmp_path):
    arq = tmp_path / 'x.py'; arq.write_text('import json\nfrom urllib.request import urlopen\nm = __import__("socket")\n', encoding='utf-8')
    assert sorted(set(importados(str(arq))) & set(REDE)) == ['socket', 'urllib']
