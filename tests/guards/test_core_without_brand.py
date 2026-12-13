"""The library core never mentions a brand: only the plugins (backends/) know manufacturers (ADR-0004). It checks the code (names and
texts), not comments or docstrings, where citing a hardware model is allowed."""
import ast, os, re

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'hw_ai_probe')
BRANDS = re.compile(r'\b(nvidia|geforce|rtx|intel|amd|radeon|qualcomm|snapdragon)\b', re.I)


def brands_in_code(source):
    """the brands in names (parts separated by _) and in the code texts, outside docstrings"""
    tree = ast.parse(source)
    docstrings = {id(n.body[0].value) for n in ast.walk(tree)
                  if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and n.body
                  and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
    brands_found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings: texts = [node.value]
        elif isinstance(node, ast.Name): texts = [node.id.replace('_', ' ')]
        elif isinstance(node, ast.Attribute): texts = [node.attr.replace('_', ' ')]
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)): texts = [node.name.replace('_', ' ')]
        elif isinstance(node, ast.arg): texts = [node.arg.replace('_', ' ')]
        else: continue
        brands_found += [m.lower() for t in texts for m in BRANDS.findall(t)]
    return brands_found


def test_the_guard_catches_a_brand_in_code_and_ignores_comments():
    assert brands_in_code('def nvidia_card():\n    return "GeForce"\n') == ['nvidia', 'geforce']
    assert brands_in_code('def f():\n    """measured on an RTX 4060"""\n    return 1  # and on a Radeon\n') == []


def test_the_core_has_no_brand_only_the_plugins():
    findings = []
    for d, folders, fs in os.walk(ROOT):
        if 'backends' in folders: folders.remove('backends')
        for f in fs:
            if f.endswith('.py'):
                m = brands_in_code(open(os.path.join(d, f), encoding='utf-8').read())
                if m: findings.append(f'{os.path.relpath(os.path.join(d, f), ROOT)}: {sorted(set(m))}')
    assert not findings, findings
