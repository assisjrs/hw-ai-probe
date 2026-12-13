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


def test_toda_sonda_em_outro_python_roda_isolada():
    """'python -c' põe a pasta atual no caminho de import — um openvino.py ou torch.py ali seria
    executado no lugar do pacote. Toda chamada a outro Python vai com -I (isolado)."""
    import json
    from hw_ai_probe.inventario import comum
    vistos = []
    def roda(cmd, timeout=60): vistos.append(cmd); return json.dumps({'openvino': True, 'ok': True})
    c = comum.Ctx(sistema='Windows', roda=roda, config={'backend_python': {}, 'python_search': []})
    c.config = {'python_search': []}
    import os
    os.environ['HW_AI_PROBE_PYTHON_TESTE'] = 'C:/py/python.exe'
    try:
        c.noutro_python('teste', 'openvino', 'print(1)')
        c._aceita('C:/py/python.exe', 'teste', ('print(1)', lambda d: True))
    finally: del os.environ['HW_AI_PROBE_PYTHON_TESTE']
    pythons = [x for x in vistos if x and x[0].endswith('python.exe')]
    assert pythons and all(x[1] == '-I' for x in pythons), pythons


def test_os_scripts_de_medida_nao_trocam_o_indice_do_dispositivo():
    """o índice da placa não pode ser reatribuído no main dos scripts de medida (uma reatribuição já trocou o índice por uma
    lista e a medida inteira da CUDA se perdia no fim): nenhum parâmetro de main() é reatribuído nesses scripts"""
    import ast, os
    from hw_ai_probe.inventario import backends
    pasta = os.path.dirname(backends.__file__)
    for nome in ('_medir_cuda.py', '_medir_openvino.py'):
        arvore = ast.parse(open(os.path.join(pasta, nome), encoding='utf-8').read())
        main = next(n for n in arvore.body if isinstance(n, ast.FunctionDef) and n.name == 'main')
        params = {a.arg for a in main.args.args}
        reatribuidos = {t.id for n in ast.walk(main) if isinstance(n, (ast.Assign, ast.AugAssign, ast.AnnAssign))
                        for t in (n.targets if isinstance(n, ast.Assign) else [n.target]) if isinstance(t, ast.Name)}
        assert not params & reatribuidos, (nome, params & reatribuidos)


def test_a_pagina_do_cpuid_nunca_e_gravavel_e_executavel_ao_mesmo_tempo():
    """a página não pode ser RWX (PAGE_EXECUTE_READWRITE); W^X — grava como RW, troca para só leitura e execução antes de rodar —
    evita alarme de antivírus e políticas corporativas"""
    import inspect
    from hw_ai_probe.inventario import instrucoes
    fonte = inspect.getsource(instrucoes._executar)
    assert '0x40' not in fonte and 'VirtualProtect' in fonte and '0x20' in fonte   # PAGE_EXECUTE_READ
