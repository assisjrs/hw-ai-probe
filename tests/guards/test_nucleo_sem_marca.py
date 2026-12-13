"""O núcleo da lib não fala em marca: só os plugins (backends/) conhecem fabricantes (ADR-0004). Olha o código (nomes e textos),
não os comentários nem as docstrings, onde citar o modelo de um hardware é permitido."""
import ast, os, re

RAIZ = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'hw_ai_probe')
MARCAS = re.compile(r'\b(nvidia|geforce|rtx|intel|amd|radeon|qualcomm|snapdragon)\b', re.I)


def marcas_no_codigo(fonte):
    """as marcas nos nomes (partes separadas por _) e nos textos do código, fora das docstrings"""
    arvore = ast.parse(fonte)
    docstrings = {id(n.body[0].value) for n in ast.walk(arvore)
                  if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and n.body
                  and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
    achadas = []
    for no in ast.walk(arvore):
        if isinstance(no, ast.Constant) and isinstance(no.value, str) and id(no) not in docstrings: textos = [no.value]
        elif isinstance(no, ast.Name): textos = [no.id.replace('_', ' ')]
        elif isinstance(no, ast.Attribute): textos = [no.attr.replace('_', ' ')]
        elif isinstance(no, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)): textos = [no.name.replace('_', ' ')]
        elif isinstance(no, ast.arg): textos = [no.arg.replace('_', ' ')]
        else: continue
        achadas += [m.lower() for t in textos for m in MARCAS.findall(t)]
    return achadas


def test_a_guarda_pega_marca_no_codigo_e_deixa_o_comentario():
    assert marcas_no_codigo('def placa_nvidia():\n    return "GeForce"\n') == ['nvidia', 'geforce']
    assert marcas_no_codigo('def f():\n    """medido numa RTX 4060"""\n    return 1  # e numa Radeon\n') == []


def test_o_nucleo_nao_tem_marca_so_os_plugins():
    achados = []
    for d, pastas, fs in os.walk(RAIZ):
        if 'backends' in pastas: pastas.remove('backends')
        for f in fs:
            if f.endswith('.py'):
                m = marcas_no_codigo(open(os.path.join(d, f), encoding='utf-8').read())
                if m: achados.append(f'{os.path.relpath(os.path.join(d, f), RAIZ)}: {sorted(set(m))}')
    assert not achados, achados
