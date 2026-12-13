"""Console de linha de comando no formato <verbo> <recurso>, sem dependências e sem saber de hardware: outro programa pode reutilizá-lo.

  <programa> <verb> <resource> [name...] [--option value | --flag] [-o table|json] [-- command...]

Cada comando é uma função f(nomes, opcoes, resto) registrada com @console.comando(verbo, recurso, ajuda) e devolve o DADO:
  lista de dicionários → tabela (cabeçalho em maiúsculas; vazio vira '-')   dicionário → 'chave: valor' por linha
  texto → como está                                                       None → nada
Com -o json, o dado sai tal qual (estável, para uma IA ler). Erro: Erro(mensagem, dica) → stderr 'error: …' + 'hint: …' e
código 2 (com -o json, {"error", "hint"} na saída). Falha inesperada → código 1, com o tipo da exceção.
Sempre existem: api-resources (os verbos e recursos), version e help.
Tudo o que sai é em inglês, como nas ferramentas de linha de comando comuns: comandos, ajuda, erros e JSON (artefato de contato com outras
pessoas e máquinas). O código por dentro segue em português."""
import json, sys

FORMATOS = ('table', 'wide', 'json')


class Erro(Exception):
    """erro esperado: a mensagem e o que fazer"""
    def __init__(self, mensagem, dica=None):
        super().__init__(mensagem); self.mensagem, self.dica = mensagem, dica


def _texto(v):
    if v is None or v == '' or v == []: return '-'
    if isinstance(v, (list, tuple)): return ', '.join(_item(x) for x in v)
    if isinstance(v, dict): return json.dumps(v, ensure_ascii=False)
    return str(v)


def _item(x):
    """dicionário dentro de lista, na tabela: os valores presentes juntos por ':' ({'name': 'cuda', 'index': 0} → cuda:0)"""
    if isinstance(x, dict): return ':'.join(str(w) for w in x.values() if w is not None)
    return _texto(x)


def tabela(linhas, colunas=None, cabecalho=True):
    """colunas: as que a tabela mostra (None = todas, como no -o wide); cabecalho=False para scripts (--no-headers)"""
    if not linhas: return '(nothing)'
    cols = [c for c in (colunas or list(dict.fromkeys(k for l in linhas for k in l)))]
    celulas = ([[c.upper() for c in cols]] if cabecalho else []) + [[_texto(l.get(c)) for c in cols] for l in linhas]
    larg = [max(len(r[i]) for r in celulas) for i in range(len(cols))]
    return '\n'.join('   '.join(r[i].ljust(larg[i]) for i in range(len(cols))).rstrip() for r in celulas)


def chave_valor(d, recuo='', colunas=None, cabecalho=True):
    """colunas: as da tabela de uma lista de dicionários dentro do dicionário (ex.: os chips do benchmark de IA)"""
    out = []
    for k, v in d.items():
        if isinstance(v, dict) and v: out += [f'{recuo}{k}:', chave_valor(v, recuo + '  ', colunas, cabecalho)]
        elif isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
            cols = colunas.get(k) if isinstance(colunas, dict) else colunas      # {lista: colunas} quando há mais de uma tabela
            out += [f'{recuo}{k}:'] + [recuo + '  ' + l for l in tabela(v, cols, cabecalho).splitlines()]
        else: out.append(f'{recuo}{k}: {_texto(v)}')
    return '\n'.join(out)


def _ler_argv(argv):
    """(posicionais, opcoes, formato, resto): --chave valor, --chave sozinha = True, -o formato, tudo depois de -- vai em resto"""
    if '--' in argv: i = argv.index('--'); argv, resto = argv[:i], argv[i + 1:]
    else: resto = []
    pos, op, fmt, k = [], {}, 'table', 0
    while k < len(argv):
        a = argv[k]
        if a in ('-o', '--output'):                                     # sempre o formato (o arquivo de saída é --file)
            if k + 1 >= len(argv): raise Erro('missing format after -o', f'use -o {" or -o ".join(FORMATOS)}')
            fmt = argv[k + 1]; k += 2; continue
        if a.startswith('--') and '=' in a:                                # --chave=valor
            nome, valor = a[2:].split('=', 1); op[nome.replace('-', '_')] = valor; k += 1; continue
        if a.startswith('--'):
            nome = a[2:].replace('-', '_')
            if k + 1 < len(argv) and not argv[k + 1].startswith('-'): op[nome] = argv[k + 1]; k += 2
            else: op[nome] = True; k += 1
            continue
        pos.append(a); k += 1
    if fmt not in FORMATOS: raise Erro(f'unknown output format: {fmt}', f'use -o {" or -o ".join(FORMATOS)}')
    return pos, op, fmt, resto


OPCOES_GLOBAIS = ('no_headers', 'help', 'version')          # valem em qualquer comando (o -o é lido à parte)


class Console:
    def __init__(self, nome, versao, descricao, apelidos=()):
        """apelidos: outros nomes do mesmo programa (um comando curto), que o autocompletar também cobre"""
        self.nome, self.versao, self.descricao, self.apelidos = nome, versao, descricao, tuple(apelidos)
        self._cmds = {}        # (verbo, recurso ou apelido) → {f, ajuda, recurso, apelidos, colunas, campos}
        self._ordem = []

    def comando(self, verbo, recurso, ajuda, apelidos=(), colunas=None, campos=None, opcoes=None):
        """colunas: as da tabela padrão (o -o wide e o json mostram todas); campos: {campo: o que é}, para o explain; opcoes: as
        opções que o comando aceita (com '_' no lugar de '-'): uma opção fora delas é erro; None = aceita qualquer uma"""
        def registra(f):
            c = {'f': f, 'ajuda': ajuda, 'recurso': recurso, 'apelidos': tuple(apelidos), 'colunas': colunas, 'campos': dict(campos or {}),
                 'opcoes': None if opcoes is None else tuple(opcoes)}
            for r in (recurso, *apelidos): self._cmds[(verbo, r)] = c
            self._ordem.append((verbo, recurso)); return f
        return registra

    def recursos(self):
        return [{'verb': v, 'resource': r, 'aliases': list(self._cmds[(v, r)]['apelidos']), 'help': self._cmds[(v, r)]['ajuda']} for v, r in self._ordem]

    FIXOS = (('api-resources', 'the verbs and resources (-o json for an AI)'), ('explain <resource>', 'the fields of a resource'),
             ('completion powershell|bash', 'a Tab-completion script'), ('version', 'name and version'), ('help', 'this list'))

    def ajuda(self):
        largura = max([len(f'{v} {r}') for v, r in self._ordem] + [len(c) for c, _ in self.FIXOS])
        cmds = '\n'.join(f'  {v} {r}'.ljust(largura + 4) + self._cmds[(v, r)]['ajuda'] for v, r in self._ordem)
        fixos = '\n'.join(f'  {c}'.ljust(largura + 4) + a for c, a in self.FIXOS)
        return (f'{self.nome} {self.versao} — {self.descricao}\n\nUsage: {self.nome} <verb> <resource> [name...] [--option value] '
                f'[-o table|wide|json] [--no-headers] [-- command...]\n\n{cmds}\n{fixos}')

    def explicar(self, recurso):
        """os campos de um recurso (pelo nome, singular ou apelido), juntando os de todos os comandos dele"""
        alvo = next((c['recurso'] for (v, r), c in self._cmds.items() if r == recurso), None)
        if alvo is None:
            alvo = next((c['recurso'] for c in self._cmds.values() if recurso in c['apelidos'] or c['recurso'].rstrip('s') == recurso.rstrip('s')), None)
        if alvo is None: raise Erro(f'unknown resource: {recurso}', f'list the resources with: {self.nome} api-resources')
        cmds = [(v, r) for v, r in self._ordem if r == alvo or r.rstrip('s') == alvo.rstrip('s')]
        campos = {}
        for v, r in cmds: campos.update(self._cmds[(v, r)]['campos'])
        return {'resource': alvo, 'commands': [f'{v} {r}' for v, r in cmds], 'fields': campos}

    def completar(self, shell):
        verbos = list(dict.fromkeys(v for v, _ in self._ordem)) + ['api-resources', 'explain', 'completion', 'version', 'help']
        por_verbo = {v: sorted({r for (vv, r) in self._cmds if vv == v}) for v in dict.fromkeys(v for v, _ in self._ordem)}
        if shell == 'powershell':
            casos = '\n'.join(f"        '{v}' {{ @({', '.join(repr(r) for r in rs)}) }}" for v, rs in por_verbo.items())
            return (f"# {self.nome}: Tab completion. Use: {self.nome} completion powershell | Out-String | Invoke-Expression\n"
                    f"Register-ArgumentCompleter -Native -CommandName {', '.join(repr(n) for n in (self.nome, *self.apelidos))} -ScriptBlock {{\n"
                    f"    param($palavra, $linha, $cursor)\n"
                    f"    $partes = @($linha.ToString().Split(' ', [StringSplitOptions]::RemoveEmptyEntries))\n"
                    f"    $n = if ($palavra) {{ $partes.Count - 1 }} else {{ $partes.Count }}\n"
                    f"    $opcoes = if ($n -le 1) {{ @({', '.join(repr(v) for v in verbos)}) }} else {{ switch ($partes[1]) {{\n{casos}\n        default {{ @() }} }} }}\n"
                    f"    $opcoes | Where-Object {{ $_ -like \"$palavra*\" }} | ForEach-Object {{ [System.Management.Automation.CompletionResult]::new($_) }}\n}}")
        if shell == 'bash':
            casos = '\n'.join(f'        {v}) opcoes="{" ".join(rs)}";;' for v, rs in por_verbo.items())
            fn = '_' + self.nome.replace('-', '_')
            return (f"# {self.nome}: Tab completion. Use: source <({self.nome} completion bash)\n{fn}() {{\n"
                    f"    local atual=${{COMP_WORDS[COMP_CWORD]}} opcoes\n"
                    f'    if [ "$COMP_CWORD" -eq 1 ]; then opcoes="{" ".join(verbos)}"\n    else case "${{COMP_WORDS[1]}}" in\n{casos}\n        *) opcoes="";;\n    esac; fi\n'
                    f'    COMPREPLY=($(compgen -W "$opcoes" -- "$atual"))\n}}\ncomplete -F {fn} {" ".join((self.nome, *self.apelidos))}')
        raise Erro(f'unsupported shell: {shell}', 'use: completion powershell or completion bash')

    def _executa(self, argv):
        """(dado, formato, colunas da tabela, cabeçalho)"""
        pos, op, fmt, resto = _ler_argv(argv)
        cab = not op.get('no_headers')
        if not pos and op.get('version'): return {'name': self.nome, 'version': self.versao}, fmt, None, cab
        if not pos or pos[0] in ('help', '-h'): return self.ajuda(), 'table', None, cab
        if pos[0] == 'api-resources': return self.recursos(), fmt, None, cab
        if pos[0] == 'version': return {'name': self.nome, 'version': self.versao}, fmt, None, cab
        if pos[0] == 'explain':
            if len(pos) < 2: raise Erro('missing resource', f'usage: {self.nome} explain <resource>  (see: {self.nome} api-resources)')
            return self.explicar(pos[1]), fmt, None, cab
        if pos[0] == 'completion': return self.completar(pos[1] if len(pos) > 1 else ''), 'table', None, cab
        verbo, recurso, nomes = pos[0], (pos[1] if len(pos) > 1 else ''), pos[2:]
        if (verbo, recurso) not in self._cmds:
            raise Erro(f'unknown command: {verbo} {recurso}'.rstrip(), f'list the commands with: {self.nome} api-resources')
        c = self._cmds[(verbo, recurso)]
        if op.get('help') or '-h' in nomes:
            return {'command': f'{self.nome} {verbo} {c["recurso"]}', 'help': c['ajuda'],
                    'options': ' '.join(f'--{o.replace("_", "-")}' for o in c['opcoes'] or ()) or None}, fmt, None, cab
        if c['opcoes'] is not None:
            fora = [o for o in op if o not in c['opcoes'] and o not in OPCOES_GLOBAIS]
            if fora:
                aceitas = ', '.join(f'--{o.replace("_", "-")}' for o in c['opcoes']) or 'none'
                raise Erro(f'unknown option: --{fora[0].replace("_", "-")}', f'{self.nome} {verbo} {c["recurso"]} accepts: {aceitas}')
        return c['f'](nomes, op, resto), fmt, (None if fmt == 'wide' else c['colunas']), cab

    def rodar(self, argv=None, saida=None, erros=None):
        saida, erros = saida or sys.stdout, erros or sys.stderr
        argv = list(sys.argv[1:] if argv is None else argv)
        antes = argv[:argv.index('--')] if '--' in argv else argv          # o formato escolhido vale também para o erro de leitura
        fmt = 'json' if any(antes[i] in ('-o', '--output') and antes[i + 1:i + 2] == ['json'] for i in range(len(antes))) else 'table'
        try:
            dado, fmt, colunas, cabecalho = self._executa(argv)
        except Erro as e:
            from hw_ai_probe.inventario.comum import sanitizar          # o erro também sem a pasta do usuário
            e.mensagem, e.dica = sanitizar(e.mensagem), sanitizar(e.dica)
            if fmt == 'json': print(json.dumps({'error': e.mensagem, 'hint': e.dica}, ensure_ascii=False), file=saida)
            else: print(f'error: {e.mensagem}' + (f'\n  hint: {e.dica}' if e.dica else ''), file=erros)
            return 2
        except Exception as e:                                            # noqa: BLE001 — o console nunca cai sem dizer o quê
            from hw_ai_probe.inventario.comum import sanitizar
            msg = sanitizar(f'{type(e).__name__}: {e}')
            if fmt == 'json': print(json.dumps({'error': msg, 'hint': None}, ensure_ascii=False), file=saida)
            else: print(f'error: {msg}', file=erros)
            return 1
        if dado is None: return 0
        if fmt == 'json': print(json.dumps(dado, ensure_ascii=False, indent=1, default=str), file=saida)
        elif isinstance(dado, list): print(tabela(dado, colunas, cabecalho), file=saida)
        elif isinstance(dado, dict): print(chave_valor(dado, colunas=colunas, cabecalho=cabecalho), file=saida)
        else: print(dado, file=saida)
        return 0
