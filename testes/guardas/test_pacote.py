"""O pacote: versão numa fonte só, os dois comandos, o Python mínimo, os avisos de terceiros de cada plugin e os ponteiros das
ferramentas de IA para o AGENTS.md. Só o que pode quebrar por uma mudança inocente noutro lugar; a redação dos documentos e o
espelho do pyproject ficam na revisão (o twine check e o job pacote do CI conferem o pacote montado)."""
import os, re

RAIZ = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
BACKENDS = os.path.join(RAIZ, 'hw_ai_probe', 'inventario', 'backends')


def _texto(rel):
    return open(os.path.join(RAIZ, *rel.split('/')), encoding='utf-8').read()


def test_todo_plugin_aparece_nos_avisos_de_terceiros():
    """cada backend usa algo de terceiros (runtime, driver, programa do sistema); plugin novo sem linha nos avisos é licença
    esquecida. Os plugins vêm da pasta, então a regra cresce com eles"""
    avisos = _texto('THIRD_PARTY_NOTICES.md')
    plugins = sorted(a[:-3] for a in os.listdir(BACKENDS) if a.endswith('.py') and not a.startswith('_'))
    assert len(plugins) >= 5, plugins
    faltam = [p for p in plugins if f'backend `{p}`' not in avisos]
    assert not faltam, f'plugins sem linha em THIRD_PARTY_NOTICES.md: {faltam}'


def test_codigo_e_testes_rodam_no_python_minimo():
    """o pyproject pede Python >= 3.10, mas uma guarda importava tomllib (3.11+). Todo .py do pacote e dos
    testes compila com a gramática do Python mínimo e não usa nome que só existe depois dele, a não ser dentro de um try (com
    alternativa). Não substitui rodar no 3.10 de verdade (o CI roda no mínimo): o parser novo aceita coisas que o 3.10 não aceitaria"""
    import ast, re
    minimo = tuple(int(x) for x in re.search(r'requires-python\s*=\s*">=(\d+)\.(\d+)"', open(os.path.join(RAIZ, 'pyproject.toml'),
                                                                                              encoding='utf-8').read()).groups())
    novos = {'tomllib', 'ExceptionGroup', 'BaseExceptionGroup', 'StrEnum', 'TaskGroup', 'Self', 'LiteralString', 'Never', 'TypeVarTuple',
             'assert_never', 'reveal_type', 'UTC', 'override', 'batched'}          # nomes da biblioteca padrão que nasceram depois do 3.10
    problemas = []
    for pasta in ('hw_ai_probe', 'testes'):
        for raiz, _, arqs in os.walk(os.path.join(RAIZ, pasta)):
            for a in arqs:
                if not a.endswith('.py'): continue
                caminho = os.path.join(raiz, a); fonte = open(caminho, encoding='utf-8').read()
                try: arvore = ast.parse(fonte, feature_version=minimo)
                except SyntaxError as e: problemas.append(f'{caminho}: syntax newer than {minimo}: {e}'); continue
                protegidos = {id(n) for t in ast.walk(arvore) if isinstance(t, ast.Try) for b in t.body for n in ast.walk(b)}
                for no in ast.walk(arvore):
                    if id(no) in protegidos: continue
                    if isinstance(no, ast.Import): nomes = [x.name.split('.')[0] for x in no.names]
                    elif isinstance(no, ast.ImportFrom): nomes = [(no.module or '').split('.')[0]] + [x.name for x in no.names]
                    elif isinstance(no, ast.Attribute): nomes = [no.attr]
                    else: continue
                    if set(nomes) & novos: problemas.append(f'{caminho}:{no.lineno}: uses {sorted(set(nomes) & novos)} (newer than Python {minimo})')
    assert not problemas, problemas


def test_a_versao_do_pacote_e_uma_so():
    """a versão mora só no VERSAO do código: o pyproject a lê de lá (dynamic) e não tem número próprio, que já ficou atrás do
    código uma vez; __version__ é o mesmo valor, a convenção do Python"""
    import re
    import hw_ai_probe
    texto = open(os.path.join(RAIZ, 'pyproject.toml'), encoding='utf-8').read()
    projeto = texto.split('[project]')[1].split('\n[')[0]
    assert not re.search(r'^version\s*=', projeto, re.M)                    # na seção [project], nenhum número fixo
    assert re.search(r'^dynamic\s*=\s*\["version"\]', texto, re.M)
    assert re.search(r'^version\s*=\s*\{attr\s*=\s*"hw_ai_probe\.VERSAO"\}', texto.split('[tool.setuptools.dynamic]')[1], re.M)
    assert hw_ai_probe.__version__ == hw_ai_probe.VERSAO and re.fullmatch(r'\d+\.\d+\.\d+(rc\d+)?', hw_ai_probe.VERSAO)


PONTEIROS = ('CLAUDE.md', 'GEMINI.md', '.github/copilot-instructions.md')


def test_cada_ferramenta_de_ia_acha_o_agents_md():
    """o AGENTS.md é a fonte única das regras; as ferramentas que procuram um arquivo próprio (Claude Code, Gemini CLI, GitHub
    Copilot) têm um ponteiro curto para ele, sem regra própria que possa divergir"""
    for nome in PONTEIROS:
        caminho = os.path.join(RAIZ, nome)
        assert os.path.exists(caminho), f'falta {nome}'
        texto = open(caminho, encoding='utf-8').read()
        assert 'AGENTS.md' in texto, f'{nome} não aponta para o AGENTS.md'
        assert len(texto.splitlines()) <= 8, f'{nome} tem regra própria: as regras moram no AGENTS.md'


def test_os_comandos_sao_o_nome_completo_e_o_apelido_curto():
    """hw-ai-probe é o nome único (documentação, scripts, agentes); hw é o apelido para o dia a dia; os dois chamam o mesmo console"""
    secao = re.search(r'^\[project\.scripts\]\s*$(.*?)(?=^\[|\Z)', _texto('pyproject.toml'), re.M | re.S).group(1)
    assert dict(re.findall(r'^([\w-]+)\s*=\s*"([^"]+)"', secao, re.M)) == {'hw-ai-probe': 'hw_ai_probe.__main__:main',
                                                                          'hw': 'hw_ai_probe.__main__:main'}
