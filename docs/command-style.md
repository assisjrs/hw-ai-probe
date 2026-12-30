# Command style

Read this before adding or changing a command or an output field; the other rules are in [AGENTS.md](../AGENTS.md).

A verb-resource command line: one predictable shape, plain English verbs, nouns for resources, the same output formats and the same
error shape for every command, so whoever learns one command can guess the others and an AI can discover everything from
`api-resources`. The engine is `hw_ai_probe/console.py` (generic: it knows nothing about hardware, so a program that uses the lib
can reuse it); the commands are registered in `hw_ai_probe/commands.py`.
- **Shape:** `hw-ai-probe <verb> <resource> [name...] [--option value | --flag] [-o table|wide|json] [--no-headers]`.
  `--option=value` is the same as `--option value`, for every option, `-o`/`--output` included (`--output=json`).
  Verbs are plain English actions (`get`, `describe`, `scan`, `run`, `set`, `logs`); resources are nouns, plural for lists
  (`get devices`) and singular for one item (`describe device gpu.0`).
- **Always present:** `api-resources` (every verb and resource, `-o json` for an AI), `explain <resource>` (what each field
  means), `completion powershell|bash` (Tab completion), `version` and `help`.
- **A command is a function** `f(names, options, rest)` registered with `@console.command(verb, resource, help_text, aliases=(...),
  columns=(...), fields={...})`. It returns DATA, never prints: a list of dicts becomes a table (upper-case headers, empty
  values as `-`), a dict becomes `key: value` lines, text stays text, `None` prints nothing.
  - `aliases`: aliases of the resource (e.g. the singular form);
  - `columns`: the columns of the default table (`-o wide` and `-o json` show all fields);
  - `fields`: the meaning of every field, shown by `explain` — every new field gets a line here.
- **Output formats:** `table` (default, for people), `wide` (all columns), `json` (the data as is, stable, for machines and
  other AIs). `--no-headers` drops the table header for scripts.
- **Errors:** raise `Error(message, hint)`: stderr gets `error: …` and `hint: …` (what to do next), exit code 2; with `-o json`
  the output is `{"error": "...", "hint": "..."}`. An unexpected failure exits with code 1 and the exception type. Messages,
  hints and unexpected-error text are sanitized (no home folder, user or host names).
- **Field names (the same in every command and every tool):** the same information has the same name wherever it appears,
  so a reader knows two outputs talk about the same thing. English `snake_case`, and:
  - a measure ends with its unit, such as `_mb` or `_gb_s` (the whole list is `units` in
    `contract.json`; `memory_mb` is a memory size in every output: a device's, a usage row's, a
    RAM module's); the pair `value` + `unit` only where the unit varies (measurements);
  - a count ends with `_count` (`device_count`, `run_count`, `thread_count`); an index is `index`;
  - a point in time ends with `_at` and is ISO 8601 UTC ending in `Z` (`started_at`, `event_at`, `measured_at`);
  - a reference to a device is `device` (`gpu.0`); inside the inventory the device's own id is `id`;
  - what went wrong is `problem`, what to do next is `hint`; a path is named by what it is (`file`, `folder`, `log`), and the
    option that takes it has the same name (`--folder` → `folder`);
  - the `raw` of a device follows the same rule (no system-specific casing such as `PNPDeviceID`).
  hw-ai-probe keeps these rules in `hw_ai_probe/contract.json` (every field, type and nullability), checked by
  `tests/guards/test_contract.py`; a change of a field bumps the contract version and migrates stored files.
- **Paths in output** show the home folder as `~`.
