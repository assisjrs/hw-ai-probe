"""Command-line console in the <verb> <resource> format, dependency-free and unaware of hardware: another program can reuse it.

  <program> <verb> <resource> [name...] [--option value | --flag] [-o table|wide|json] [-- command...]  (-- only for a command that runs one)

Each command is a function f(names, options, rest) registered with @console.command(verb, resource, help_text) and returns the DATA:
  list of dicts -> table (uppercase header; empty becomes '-')   dict -> 'key: value' per line
  text -> as is                                                  None -> nothing
With -o json, the data comes out as is (stable, for an AI to read). Error: Error(message, hint) -> stderr 'error: ...' + 'hint: ...' and
exit code 2 (with -o json, {"error", "hint"} on the output). Unexpected failure -> exit code 1, with the exception type.
These always exist: api-resources (the verbs and resources), version and help.
Everything that is output is in English, as in common command-line tools: commands, help, errors and JSON (the part other people
and machines deal with)."""
import json, re, sys

FORMATS = ('table', 'wide', 'json')


class Error(Exception):
    """expected error: the message and what to do about it"""
    def __init__(self, message, hint=None):
        super().__init__(message); self.message, self.hint = message, hint


def _text(v):
    if v is None or v == '' or v == []: return '-'
    if isinstance(v, (list, tuple)): return ', '.join(_item(x) for x in v)
    if isinstance(v, dict): return json.dumps(v, ensure_ascii=False)
    return str(v)


def _item(x):
    """a dict inside a list, in the table: the present values joined by ':' ({'name': 'cuda', 'index': 0} → cuda:0)"""
    if isinstance(x, dict): return ':'.join(str(w) for w in x.values() if w is not None)
    return _text(x)


def _cell(v):
    """a table cell is one line: the lines of a value with several (a traceback) join with ' | ' (-o json keeps the text as it is)"""
    t = _text(v)
    return ' | '.join(l.strip() for l in t.splitlines() if l.strip()) if '\n' in t else t


def table(rows, columns=None, header_row=True):
    """columns: the ones the table shows (None = all, as in -o wide; a function of the rows when they depend on the data);
    header_row=False for scripts (--no-headers)"""
    if not rows: return '(nothing)'
    if callable(columns): columns = columns(rows)
    cols = [c for c in (columns or list(dict.fromkeys(k for l in rows for k in l)))]
    cells = ([[c.upper() for c in cols]] if header_row else []) + [[_cell(l.get(c)) for c in cols] for l in rows]
    widths = [max(len(r[i]) for r in cells) for i in range(len(cols))]
    return '\n'.join('   '.join(r[i].ljust(widths[i]) for i in range(len(cols))).rstrip() for r in cells)


def _wide(columns):
    """the columns of -o wide: every key of the rows (None); when the default columns are a function of the rows, those first, in
    their order (a column only a later row has would otherwise go to the end), then the rest; {list: columns} for nested tables"""
    if isinstance(columns, dict): return {k: _wide(v) for k, v in columns.items()}
    if not callable(columns): return None
    def every(rows):
        first = list(columns(rows))
        return first + [k for k in dict.fromkeys(k for l in rows for k in l) if k not in first]
    return every


def key_value(d, indent='', columns=None, header_row=True):
    """columns: those of the table for a list of dicts inside the dict (e.g. the chips of the AI benchmark)"""
    out = []
    for k, v in d.items():
        if isinstance(v, dict) and v: out += [f'{indent}{k}:', key_value(v, indent + '  ', columns, header_row)]
        elif isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
            cols = columns.get(k) if isinstance(columns, dict) else columns      # {list: columns} when there is more than one table
            out += [f'{indent}{k}:'] + [indent + '  ' + l for l in table(v, cols, header_row).splitlines()]
        else: out.append(f'{indent}{k}: {_text(v)}')
    return '\n'.join(out)


def _parse_argv(argv):
    """(positionals, options, format, rest): --key value, a lone --key = True, -o format, everything after -- goes in rest"""
    if '--' in argv: i = argv.index('--'); argv, rest = argv[:i], argv[i + 1:]
    else: rest = []
    pos, op, fmt, k = [], {}, 'table', 0
    while k < len(argv):
        a = argv[k]
        if a in ('-o', '--output'):                                     # always the format (the output file is --file)
            if k + 1 >= len(argv): raise Error('missing format after -o', f'use -o {" or -o ".join(FORMATS)}')
            fmt = argv[k + 1]; k += 2; continue
        if a.startswith('--output='):
            fmt = a.split('=', 1)[1]
            if not fmt: raise Error('missing format after -o', f'use -o {" or -o ".join(FORMATS)}')
            k += 1; continue
        if a.startswith('--') and '=' in a:                                # --key=value
            name, value = a[2:].split('=', 1); op[name.replace('-', '_')] = value; k += 1; continue
        if a.startswith('--'):
            name = a[2:].replace('-', '_')
            following = argv[k + 1] if k + 1 < len(argv) else None              # a negative number is a value, not an option
            if following is not None and (not following.startswith('-') or re.fullmatch(r'-\d+(\.\d+)?', following)):
                op[name] = following; k += 2
            else: op[name] = True; k += 1
            continue
        pos.append(a); k += 1
    if fmt not in FORMATS: raise Error(f'unknown output format: {fmt}', f'use -o {" or -o ".join(FORMATS)}')
    return pos, op, fmt, rest


def _utf8(stream):
    """a redirected stream on Windows uses the ANSI code page (cp1252), which cannot write '→' and writes '×' as a byte that is not
    UTF-8: it is switched to UTF-8. A console is left alone (Python already writes Unicode to it)"""
    encoding = (getattr(stream, 'encoding', None) or 'utf-8').lower().replace('-', '')
    if encoding != 'utf8' and hasattr(stream, 'reconfigure') and not (hasattr(stream, 'isatty') and stream.isatty()):
        try: stream.reconfigure(encoding='utf-8', errors='replace')
        except (ValueError, OSError): pass                            # noqa: S110 — a stream that cannot change keeps its own
    return stream


GLOBAL_OPTIONS = ('no_headers', 'help', 'version')          # valid on any command (-o is read separately)


class Console:
    def __init__(self, name, version, description, aliases=()):
        """aliases: other names for the same program (a short command), which tab completion also covers"""
        self.name, self.version, self.description, self.aliases = name, version, description, tuple(aliases)
        self._cmds = {}        # (verb, resource or alias) -> {f, help, resource, aliases, columns, fields, options}
        self._order = []

    def command(self, verb, resource, help_text, aliases=(), columns=None, fields=None, options=None, text=None, names=(), takes_command=False,
                options_by_name=None, failed=None):
        """columns: those of the default table (-o wide and json show all of them); fields: {field: what it is}, for explain; options: the
        options the command accepts (with '_' in place of '-'): an option outside them is an error; None = accepts any; text: the field
        that holds a document, printed as is in table mode (JSON keeps the whole object); names: the fixed names the command takes
        (offered by Tab completion); takes_command: it runs the command given after -- (any other command refuses one);
        options_by_name: {name: its options}, when the first name decides the options (Tab offers only those after that name; the
        command itself refuses the others); failed: a function of the data that says whether what it tells is a failure: the data comes
        out all the same, with exit code 1"""
        def register_fn(f):
            c = {'f': f, 'help': help_text, 'resource': resource, 'aliases': tuple(aliases), 'columns': columns, 'fields': dict(fields or {}),
                 'options': None if options is None else tuple(options), 'text': text, 'names': tuple(names),
                 'takes_command': takes_command, 'options_by_name': {n: tuple(o) for n, o in (options_by_name or {}).items()},
                 'failed': failed or (lambda data: False)}
            for r in (resource, *aliases): self._cmds[(verb, r)] = c
            self._order.append((verb, resource)); return f
        return register_fn

    def resources(self):
        return [{'verb': v, 'resource': r, 'aliases': list(self._cmds[(v, r)]['aliases']), 'help': self._cmds[(v, r)]['help']} for v, r in self._order]

    BUILTIN_COMMANDS = (('api-resources', 'the verbs and resources (-o json for an AI)'), ('explain <resource>', 'the fields of a resource'),
             ('completion powershell|bash', 'a Tab-completion script'), ('version', 'name and version'), ('help', 'this list'))

    def help(self):
        width = max([len(f'{v} {r}') for v, r in self._order] + [len(c) for c, _ in self.BUILTIN_COMMANDS])
        cmds = '\n'.join(f'  {v} {r}'.ljust(width + 4) + self._cmds[(v, r)]['help'] for v, r in self._order)
        fixed = '\n'.join(f'  {c}'.ljust(width + 4) + a for c, a in self.BUILTIN_COMMANDS)
        return (f'{self.name} {self.version} — {self.description}\n\nUsage: {self.name} <verb> <resource> [name...] [--option value] '
                f'[-o table|wide|json] [--no-headers]{" [-- command...]" if any(c["takes_command"] for c in self._cmds.values()) else ""}'
                f'\n\n{cmds}\n{fixed}')

    def explain(self, resource):
        """the fields of a resource (by name, singular or alias), merging those of all its commands"""
        target = next((c['resource'] for (v, r), c in self._cmds.items() if r == resource), None)
        if target is None:
            target = next((c['resource'] for c in self._cmds.values() if resource in c['aliases'] or c['resource'].rstrip('s') == resource.rstrip('s')), None)
        if target is None: raise Error(f'unknown resource: {resource}', f'list the resources with: {self.name} api-resources')
        cmds = [(v, r) for v, r in self._order if r == target or r.rstrip('s') == target.rstrip('s')]
        fields = {}
        for v, r in cmds:                                   # the first command that defines a field keeps its meaning
            for k, text in self._cmds[(v, r)]['fields'].items(): fields.setdefault(k, text)
        return {'resource': target, 'commands': [f'{v} {r}' for v, r in cmds], 'fields': fields}

    SHELLS = ('powershell', 'bash')

    def _completion_words(self):
        """what Tab offers: verbs; per verb, its resources (explain: every resource; completion: the shells); per command, its names and,
        after a '-', its options"""
        verbs = list(dict.fromkeys(v for v, _ in self._order)) + ['api-resources', 'explain', 'completion', 'version', 'help']
        by_verb = {v: sorted({r for (vv, r) in self._cmds if vv == v}) for v in dict.fromkeys(v for v, _ in self._order)}
        by_verb['explain'] = sorted({r for (_, r) in self._cmds}); by_verb['completion'] = list(self.SHELLS)
        flags = lambda options: [f"--{o.replace('_', '-')}" for o in (options or ())] + ['-o', '--no-headers']
        per_cmd = {f'{v} {r}': (list(c['names']), flags(c['options']), {n: flags(o) for n, o in c['options_by_name'].items()})
                   for (v, r), c in self._cmds.items()}
        return verbs, by_verb, per_cmd

    def completion(self, shell):
        """the Tab completion script of the shell: verbs, resources, names, options (those of the first name typed, when it has
        its own) and formats"""
        verbs, by_verb, per_cmd = self._completion_words()
        q = lambda words: ', '.join(repr(w) for w in words)
        if shell == 'powershell':
            cases = '\n'.join(f"        '{v}' {{ @({q(rs)}) }}" for v, rs in by_verb.items())
            by_name = lambda b: (', @{' + '; '.join(f"'{n}' = @({q(f)})" for n, f in b.items()) + '}') if b else ''
            cmds = '\n'.join(f"        '{k}' {{ ,@(@({q(n)}), @({q(f)}){by_name(b)}) }}" for k, (n, f, b) in per_cmd.items())
            return (f"# {self.name}: Tab completion. Use: {self.name} completion powershell | Out-String | Invoke-Expression\n"
                    f"Register-ArgumentCompleter -Native -CommandName {q((self.name, *self.aliases))} -ScriptBlock {{\n"
                    f"    param($word, $line, $cursor)\n"
                    f"    $parts = @($line.ToString().Split(' ', [StringSplitOptions]::RemoveEmptyEntries))\n"
                    f"    $n = if ($word) {{ $parts.Count - 1 }} else {{ $parts.Count }}\n"
                    f"    $options = if ($n -le 1) {{ @({q(verbs)}) }} elseif ($n -eq 2) {{ switch ($parts[1]) {{\n{cases}\n        default {{ @() }} }} }}\n"
                    f"    elseif ($parts[$n - 1] -eq '-o') {{ @({q(FORMATS)}) }}\n"
                    f"    else {{ $c = switch (\"$($parts[1]) $($parts[2])\") {{\n{cmds}\n        default {{ ,@(@(), @()) }} }}\n"
                    f"        if ($word -like '-*') {{ if ($c.Count -gt 2 -and $parts.Count -gt 3 -and $c[2].ContainsKey($parts[3])) {{ $c[2][$parts[3]] }} else {{ $c[1] }} }} elseif ($parts[$n - 1] -like '-*') {{ @() }} elseif ($n -eq 3) {{ $c[0] }} else {{ @() }} }}\n"
                    f"    $options | Where-Object {{ $_ -like \"$word*\" }} | ForEach-Object {{ [System.Management.Automation.CompletionResult]::new($_) }}\n}}")
        if shell == 'bash':
            cases = '\n'.join(f'        {v}) options="{" ".join(rs)}";;' for v, rs in by_verb.items())
            by_name = lambda b: (' case "${COMP_WORDS[3]}" in ' + ' '.join(f'{n}) flags="{" ".join(f)}";;' for n, f in b.items()) + ' esac;'
                                 if b else '')
            cmds = '\n'.join(f'        "{k}") names="{" ".join(n)}"; flags="{" ".join(f)}";{by_name(b)};' for k, (n, f, b) in per_cmd.items())
            fn = '_' + self.name.replace('-', '_')
            return (f"# {self.name}: Tab completion. Use: source <({self.name} completion bash)\n{fn}() {{\n"
                    f"    local cur=${{COMP_WORDS[COMP_CWORD]}} prev=${{COMP_WORDS[COMP_CWORD-1]}} options names flags\n"
                    f'    if [ "$COMP_CWORD" -eq 1 ]; then options="{" ".join(verbs)}"\n'
                    f'    elif [ "$COMP_CWORD" -eq 2 ]; then case "${{COMP_WORDS[1]}}" in\n{cases}\n        *) options="";;\n    esac\n'
                    f'    elif [ "$prev" = "-o" ]; then options="{" ".join(FORMATS)}"\n'
                    f'    else case "${{COMP_WORDS[1]}} ${{COMP_WORDS[2]}}" in\n{cmds}\n    esac\n'
                    f'        if [[ "$cur" == -* ]]; then options="$flags"\n'
                    f'        elif [[ "$prev" == -* || "$prev" == "=" ]]; then options=""\n'      # an option's value: files (complete -o default)
                    f'        elif [ "$COMP_CWORD" -eq 3 ]; then options="$names"\n        else options=""; fi\n    fi\n'
                    f'    COMPREPLY=($(compgen -W "$options" -- "$cur"))\n}}\ncomplete -o default -F {fn} {" ".join((self.name, *self.aliases))}')
        raise Error(f'unsupported shell: {shell}', 'use: completion powershell or completion bash')

    def _execute(self, argv):
        """(data, format, table columns, header, exit code)"""
        pos, op, fmt, rest = _parse_argv(argv)
        header = not op.get('no_headers')
        if not pos and op.get('version'): return {'name': self.name, 'version': self.version}, fmt, None, header, 0
        if not pos or pos[0] in ('help', '-h'): return self.help(), 'table', None, header, 0
        if pos[0] == 'api-resources': return self.resources(), fmt, None, header, 0
        if pos[0] == 'version': return {'name': self.name, 'version': self.version}, fmt, None, header, 0
        if pos[0] == 'explain':
            if len(pos) < 2: raise Error('missing resource', f'usage: {self.name} explain <resource>  (see: {self.name} api-resources)')
            return self.explain(pos[1]), fmt, None, header, 0
        if pos[0] == 'completion':
            if len(pos) < 2: raise Error('missing shell', f'usage: {self.name} completion {"|".join(self.SHELLS)}')
            return self.completion(pos[1]), 'table', None, header, 0
        verb, resource, names = pos[0], (pos[1] if len(pos) > 1 else ''), pos[2:]
        if (verb, resource) not in self._cmds:
            raise Error(f'unknown command: {verb} {resource}'.rstrip(), f'list the commands with: {self.name} api-resources')
        c = self._cmds[(verb, resource)]
        if op.get('help') or '-h' in names:
            return {'command': f'{self.name} {verb} {c["resource"]}', 'help': c['help'],
                    'options': ' '.join(f'--{o.replace("_", "-")}' for o in c['options'] or ()) or None}, fmt, None, header, 0
        if c['options'] is not None:
            outside = [o for o in op if o not in c['options'] and o not in GLOBAL_OPTIONS]
            if outside:
                accepted = ', '.join(f'--{o.replace("_", "-")}' for o in c['options'])
                takes = f'accepts: {accepted}, plus -o and --no-headers' if accepted else 'takes no options besides -o and --no-headers'
                raise Error(f'unknown option: --{outside[0].replace("_", "-")}', f'{self.name} {verb} {c["resource"]} {takes}')
        if rest and not c['takes_command']:
            raise Error(f'unexpected command after --: {" ".join(rest)}', f'{self.name} {verb} {c["resource"]} takes no command after --')
        data = c['f'](names, op, rest); code = 1 if c['failed'](data) else 0
        if c['text'] and fmt != 'json' and isinstance(data, dict) and c['text'] in data: return data[c['text']].rstrip('\n'), fmt, None, header, code
        return data, fmt, (_wide(c['columns']) if fmt == 'wide' else c['columns']), header, code

    def run(self, argv=None, output=None, errors=None):
        output, errors = _utf8(output or sys.stdout), _utf8(errors or sys.stderr)
        argv = list(sys.argv[1:] if argv is None else argv)
        before = argv[:argv.index('--')] if '--' in argv else argv          # the chosen format also applies to a parsing error
        fmt = 'json' if ('--output=json' in before or any(before[i] in ('-o', '--output') and before[i + 1:i + 2] == ['json'] for i in range(len(before)))) else 'table'
        try:
            data, fmt, columns, header_row, code = self._execute(argv)
        except Error as e:
            from hw_ai_probe.inventory.common import sanitize          # the error too, without the user folder
            e.message, e.hint = sanitize(e.message), sanitize(e.hint)
            if fmt == 'json': print(json.dumps({'error': e.message, 'hint': e.hint}), file=output)
            else: print(f'error: {e.message}' + (f'\n  hint: {e.hint}' if e.hint else ''), file=errors)
            return 2
        except Exception as e:                                            # noqa: BLE001 — the console never fails without saying what
            from hw_ai_probe.inventory.common import sanitize
            msg = sanitize(f'{type(e).__name__}: {e}')
            if fmt == 'json': print(json.dumps({'error': msg, 'hint': None}), file=output)
            else: print(f'error: {msg}', file=errors)
            return 1
        if data is None: return code
        if fmt == 'json': print(json.dumps(data, indent=1, default=str), file=output)       # ASCII: readable in any code page
        elif isinstance(data, list): print(table(data, columns, header_row), file=output)
        elif isinstance(data, dict): print(key_value(data, columns=columns, header_row=header_row), file=output)
        else: print(data, file=output)
        return code
