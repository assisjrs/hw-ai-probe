"""O pacote e o que vem com ele: metadados do pyproject, versão numa fonte só, licenças, comandos, Python mínimo e as instruções
para agentes de IA."""
import os, re, subprocess

RAIZ = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))


def _projeto():
    """a seção [project] do pyproject.toml: pelo tomllib (3.11+) ou, no Python 3.10, pelos campos de texto e de tabela em linha"""
    import re
    caminho = os.path.join(RAIZ, 'pyproject.toml')
    try:
        import tomllib
        return tomllib.load(open(caminho, 'rb'))['project']
    except ImportError:
        texto = open(caminho, encoding='utf-8').read(); secao = re.search(r'^\[project\]\s*$(.*?)(?=^\[)', texto, re.M | re.S).group(1)
        out = {k: v for k, v in re.findall(r'^(\w[\w-]*)\s*=\s*"([^"]*)"', secao, re.M)}
        out.update({k: dict(re.findall(r'(\w+)\s*=\s*"([^"]*)"', v)) for k, v in re.findall(r'^(\w[\w-]*)\s*=\s*\{([^}]*)\}', secao, re.M)})
        return out


def test_os_metadados_do_pacote_saem_em_ingles():
    """a descrição do pyproject.toml aparece fora (pip, GitHub): artefato externo em inglês"""
    import re
    meta = _projeto()
    assert not re.search(r'[ãçéêíóôõú]|\b(de|do|da|que|em|sem|com)\b', meta['description'], re.I), meta['description']


def test_licenca_propria_e_de_terceiros():
    """LICENSE (MIT) e THIRD_PARTY_NOTICES.md com o que a lib usa de terceiros; o git guarda os dois"""
    lic = open(os.path.join(RAIZ, 'LICENSE'), encoding='utf-8').read()
    assert lic.startswith('MIT License') and 'Permission is hereby granted, free of charge' in lic
    meta = _projeto()
    assert meta['license'] == 'MIT' and meta['readme'] == 'README.md'
    terceiros = open(os.path.join(RAIZ, 'THIRD_PARTY_NOTICES.md'), encoding='utf-8').read()
    for nome in ('OpenVINO', 'ONNX Runtime', 'NumPy', 'nvidia-smi', 'Vulkan', 'ROCm', 'pytest'):
        assert nome in terceiros, nome
    ignorados = subprocess.run(['git', 'check-ignore', 'LICENSE', 'THIRD_PARTY_NOTICES.md'], cwd=RAIZ, capture_output=True, text=True).stdout.split()
    assert ignorados == []


def test_a_skill_se_basta_e_aponta_para_a_parte_2():
    """a skill carrega sozinha, então traz o quando usar, o fluxo e as regras, e diz
    que a ferramenta se documenta (api-resources, explain); a parte 2 do README é o aprofundamento"""
    skill = open(os.path.join(RAIZ, 'SKILL.md'), encoding='utf-8').read()
    for item in ('## When to use', 'api-resources -o json', 'explain', 'README.md', 'Part 2', '-o json', 'hint'):
        assert item in skill, item


def test_ha_instrucoes_para_outras_ias():
    """AGENTS.md e CLAUDE.md dão a qualquer agente as regras de engenharia, arquitetura e produto; o CLAUDE.md
    puxa o AGENTS.md (uma fonte só) e o git guarda os dois"""
    agents = open(os.path.join(RAIZ, 'AGENTS.md'), encoding='utf-8').read()
    for regra in ('measures, it does not decide', 'standard library', 'TDD', 'UTC', '-o json', 'self-check', 'Recycle Bin', 'kill',
                  '## Command style', 'api-resources', 'explain', '--no-headers', 'apelidos', 'campos', 'completion',   # o estilo dos comandos
                  '## Non-negotiables', 'SOLID', 'DRY', 'verb-resource command line',
                  'docs/adr', 'CHANGELOG.md'):                                    # TDD, SOLID e DRY no topo
        assert regra in agents, regra
    assert '@AGENTS.md' in open(os.path.join(RAIZ, 'CLAUDE.md'), encoding='utf-8').read()
    ignorados = subprocess.run(['git', 'check-ignore', 'AGENTS.md', 'CLAUDE.md'], cwd=RAIZ, capture_output=True, text=True).stdout.split()
    assert ignorados == []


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


def test_avisos_de_terceiros_tem_o_que_a_medida_de_ia_usa():
    """os avisos de terceiros listam todo runtime e toda API que a lib usa, inclusive o PyTorch (a medida da NVIDIA) e a API do
    driver da NVIDIA (os TOPS declarados)"""
    terceiros = open(os.path.join(RAIZ, 'THIRD_PARTY_NOTICES.md'), encoding='utf-8').read()
    for nome in ('PyTorch', 'CUDA driver API'):
        assert nome in terceiros, nome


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


def test_os_metadados_do_pacote_estao_completos():
    """a página do PyPI mostra licença (com os avisos de terceiros), autores, classificações e os endereços do repositório"""
    texto = open(os.path.join(RAIZ, 'pyproject.toml'), encoding='utf-8').read()
    for trecho in ('license = "MIT"', 'license-files = ["LICENSE", "THIRD_PARTY_NOTICES.md"]', 'authors = [{name = ', 'maintainers = [{name = ',
                   'keywords = [', 'classifiers = [', '"Operating System :: Microsoft :: Windows"', '"Operating System :: POSIX :: Linux"',
                   '[project.urls]', 'https://github.com/assisjrs/hw-ai-probe', 'setuptools>=77'):
        assert trecho in texto, trecho
    assert 'License :: OSI Approved' not in texto                          # com o license da PEP 639 o classificador de licença é erro


PONTEIROS = ('CLAUDE.md', 'GEMINI.md', '.github/copilot-instructions.md')


def test_cada_ferramenta_de_ia_acha_o_agents_md():
    """o AGENTS.md é a fonte única das regras; as ferramentas que procuram um arquivo próprio (Claude Code, Gemini CLI, GitHub
    Copilot) têm um ponteiro curto para ele, versionado, sem regra própria que possa divergir"""
    for nome in PONTEIROS:
        caminho = os.path.join(RAIZ, nome)
        assert os.path.exists(caminho), f'falta {nome}'
        texto = open(caminho, encoding='utf-8').read()
        assert 'AGENTS.md' in texto, f'{nome} não aponta para o AGENTS.md'
        assert len(texto.splitlines()) <= 8, f'{nome} tem regra própria: as regras moram no AGENTS.md'
    ignorados = subprocess.run(['git', '-C', RAIZ, 'check-ignore', *PONTEIROS], capture_output=True, text=True).stdout.split()
    assert not ignorados, f'ignorados pelo git: {ignorados}'


def test_os_comandos_sao_o_nome_completo_e_o_apelido_curto():
    """hw-ai-probe é o nome único (documentação, scripts, agentes); hw é o apelido para o dia a dia; os dois chamam o mesmo console"""
    scripts = _projeto().get('scripts') or {}
    if not scripts:                                                       # o Python 3.10 lê o pyproject sem o tomllib
        texto = open(os.path.join(RAIZ, 'pyproject.toml'), encoding='utf-8').read()
        secao = re.search(r'^\[project\.scripts\]\s*$(.*?)(?=^\[|\Z)', texto, re.M | re.S).group(1)
        scripts = dict(re.findall(r'^([\w-]+)\s*=\s*"([^"]+)"', secao, re.M))
    assert scripts == {'hw-ai-probe': 'hw_ai_probe.__main__:main', 'hw': 'hw_ai_probe.__main__:main'}
