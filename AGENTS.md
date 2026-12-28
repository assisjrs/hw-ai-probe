# AGENTS.md — how to work on hw-ai-probe

Instructions for any AI agent (or person) changing this repository. They record the project's rules for engineering,
architecture and product. When a rule here conflicts with a habit of yours, the rule wins; when something is not covered, ask
the project owner instead of guessing. README.md (with docs/reference.md for the depth) describes the library and
how to use it; plugins/hw-ai-probe/skills/hw-ai-probe/SKILL.md is what an agent loads to use it (inside the Claude Code plugin; a copy of hw_ai_probe/agent_skill.md, which ships in the package); this file describes how to change it.

## Non-negotiables
- **TDD.** No production code without a test written first, run alone, and seen failing for the right reason — the failing test
  is the proof that it catches the defect. Then the code, then the whole suite. A bug fix starts with the test that reproduces it.
- **SOLID.** One responsibility per module and per file (inventory collectors per OS, one plugin per backend, benchmarks,
  usage, watchdog, console, commands); dependencies only point down (the console knows nothing about devices; collectors know
  nothing about the console); new hardware support is added as a plugin or collector, not by editing unrelated code.
- **DRY.** One source of truth for every rule, datum and reading: one function writes each file, one module reads each kind of
  hardware data (e.g. GPU usage only in `gpu_usage`/plugins), one place defines each threshold (a named constant), one document
  holds each piece of documentation (README for usage, SKILL for loading, AGENTS for changing — they link, they do not copy).
- **Where each kind of text lives.**
  - *Comments and docstrings* explain the code: what it does, its contract (inputs, outputs, units, when it returns None) and
    the non-obvious technical why. A test docstring says the behavior it protects and the defect it catches. When the why is a
    decision with context and alternatives, write a short pointer (`ADR-0007`) instead of the story.
  - *ADRs* (`docs/adr/`) record each architectural decision: date, context, decision, alternatives, consequences,
    measured evidence and where it lives in the code. A new decision is a new ADR from `0000-modelo.md`, added to the index; an
    accepted ADR is not rewritten: a change is a new ADR that supersedes it ("Substituído por ADR-NNNN"). The one edit allowed
    in place is the name or path of a file that was renamed, so that "where it lives in the code" stays true.
  - *CHANGELOG.md* (Keep a Changelog format) lists what changed for whoever uses the library, per version:
    Added, Changed, Fixed, Removed. Add the entry under "Unreleased" in the same change. Keep the text concise, focused on the
    user of the library, with only the detail that matters to them: the symptom and what happens now, not the investigation.
    A fix that changes what a caller receives (an exit code, a value, a column) goes under Changed; inside Fixed, the entries
    are grouped by area.
  - *Commit messages* describe the change technically. The `Co-Authored-By` trailer is allowed (tool attribution,
    not conversation).
  - None of them exposes conversations (with people, assistants or tools: who asked, who reviewed, quotes) or personal data,
    and none mentions the programs that use the library: a person who downloads it needs nothing else. Dates, version
    numbers, measured numbers and hardware models are fine, in comments too.
  - Example. Good: `# several sizes above twice the cache; the best one counts (ADR-0007)`. Not allowed: a comment saying who
    asked for it, quoting a chat, or crediting a review.
  - *ADR numbering:* the next free number, never reused; `0000` is the template. *CHANGELOG scope:* what a user of the library
    notices (features, behaviour, output fields, fixes, removals); tests, CI and internal refactors stay out, and the hardware
    something was tested on goes to `docs/reference-machines/`, not to the CHANGELOG. *Release:* rename
    "Unreleased" to `[X.Y.Z] - YYYY-MM-DD`, open a new empty "Unreleased", update the links at the end of the file, set
    `VERSION` to the same number (so a clone answers the version it is at), and publish a GitHub Release whose tag is `vX.Y.Z`
    (a pre-release with `vX.Y.ZrcN` is a TestPyPI rehearsal) and whose notes are that CHANGELOG section. The published number
    comes from the tag: `.github/workflows/publish.yml` writes it into `VERSION` before building, whatever the file says. It
    publishes only when the repository variable `PUBLISH_PYPI` is `true` and the suite passes. Every version goes through TestPyPI first:
    the smoke test runs on what was installed from there, and only then the same files go to PyPI, where it runs again. If a job fails,
    use "Re-run failed jobs", which keeps the files; a version that is on TestPyPI with other content needs a new number. Before the release, `hw_ai_probe/smoke.py` gets checks (`@promise`) that what
    the version adds works, as far as it can be seen from outside; the checks of the older versions stay, so that what worked keeps
    working (ADR-0032). A promise leaves `smoke.py` only when the version removes or breaks on purpose what it promised, in the same
    change, and the CHANGELOG says why. The smoke test ships in the package, runs on each version installed and serves any machine
    (ADR-0045): a check finds the chips at run time, names no brand and no path, is SKIP with the reason for what the machine does not have, passes
    with a CPU only on Windows and on Linux, uses no network and leaves nothing behind. macOS does not block a release: before the tag, its job gets up to three tries on the commit of `main` to be
    published. If it passes, go on; if no runner came, the project owner decides whether to publish; if the code failed, stop. A
    rehearsal does not wait for it.
  - `tests/guards/test_adrs.py` checks only what something else relies on (unique numbers, title, status, date, index,
    references); the sections follow `0000-modelo.md`. The content rules above (no conversation, no personal data) have no
    test: the agent checks them before each commit (see Privacy and safety).

## Product: what this library is (and is not)
- It **measures, it does not decide.** It answers "what hardware is this machine and how does it perform": devices, backends,
  memory, disks, instruction sets, live usage, quick memory/disk benchmarks and run watchdogs. Deciding where and when to run
  something is the job of whoever uses this library (a scheduler, for example). Never add scheduling policy, chip preferences
  or logic that picks the device here. It may say which chip or runtime measures best (e.g. `best_score`), but it does not
  choose where to run.
- It **does not deal with AI tasks or models.** AI benchmarks with models (models running on each chip with checked answers),
  the model × device matrix and the calibration of chip order live in the scheduler. Do not add task names, model names or
  model weights here; generic sizes (7B, int4) are fine.
  What it does measure for AI is synthetic and model-free: the declared and measured TOPS (matrix multiplication in int8 and
  fp16), the memory bandwidth (matrix × vector) and the AI score of each chip and of the machine (`hw_ai_probe/ai.py`; each
  runtime's measurement lives in its plugin, `_measure_<backend>.py`, run in that runtime's Python with `-I`), how many synthetic
  jobs a chip takes at once, the memory a card really gives, and image and video work without AI (ADR-0026 to ADR-0029).
  `run benchmark custom` runs a program of the caller, which may run a real model: the program, the input and the expected answer
  come from the caller, and nothing about a task or a model enters the code (ADR-0030).
- **Vendor-agnostic.** No brand words ("rtx", "arc", "nvidia" as a role…) in the core logic. Devices are `type.number`
  (`cpu.0`, `gpu.0`, `npu.0`); among GPUs, `gpu.0` has the most dedicated memory. A device the library does not recognise is
  never dropped: it is listed with `identified: false` and the raw system data. Identity comes from the operating system;
  backends (cuda, openvino, directml, vulkan, rocm, metal) are plugins that only add to `backends` and `hint`.
  Brand words may appear in the plugins (`inventory/backends/`), where a piece of information or a check can only be identified
  by the brand, and in comments and docstrings anywhere; nowhere else in the code (`tests/guards/test_core_without_brand.py`
  checks it).
- **Stable output for machines.** `-o json`, the files the library writes and the dicts of its Python API are a contract,
  written in `hw_ai_probe/contract.json` (schema ids: `hw-ai-probe/inventory/v3`, `hw-ai-probe/measurements/v2`). A breaking
  change gets a new version and a migration of existing files — no compatibility shims kept in the code.
- **Users:** the scheduler (as a Python library and through the console) and other AIs (through `api-resources -o json` and
  `explain <resource>`). Error messages must tell the reader what to do next. Output that is not an error may carry a `hint`
  too, to help whoever called the command.

## Architecture
- **Stateless, and it writes only where it is told to.** The caller says where to write (`--file`, `--folder`, `--log`); without
  it, commands only show. The library keeps nothing between runs, except the user's own configuration in
  `~/.hw-ai-probe/config.json` (or `HW_AI_PROBE_CONFIG`), which only `set backend-python` and `set python-search` write.
- **Core = Python standard library only** (Python ≥ 3.10). Anything else is optional and discovered at run time: a plugin whose
  tool or module is missing simply does not report, without errors. A backend living in another Python environment is reached
  through the configuration (`backend_python`, `python_search`), never by importing it here.
- **One responsibility per module** (SOLID): `inventory/` collects devices (one collector per OS, one plugin per backend),
  `benchmarks.py` measures memory and disk, `ai.py` measures the AI capability and computes the score,
  `concurrency.py`, `vram.py`, `image.py` and `video.py` measure one question each over `chips.py` (which chips, which runtime, the job
  process and the conditions; the scripts of the jobs are the `JOBS` of each plugin), `smoke.py` tests the installed package from outside, `custom.py` runs and measures a program of the caller,
  `compare.py` compares its answer with the expected one, `benchmark_process.py` runs any benchmark in a child process with a time limit, `usage.py`/`gpu_usage.py`
  read live usage, `power.py` reads the power source and profile, `screen.py` the state of the screen, `processes.py` reads the system processes and the memory of each one, `sentinel.py`
  watches runs, `run_memory.py` follows the memory a program takes while it runs, `measurements.py` reads and writes the measurements file, `contract.py` validates the outputs against
  `contract.json`, `console.py` is the generic console, `commands.py` registers the commands. Put new code where
  its responsibility already lives; do not duplicate a reading that another module already does.
- **Data in files, named rulers in code.** Thresholds and limits are named constants (e.g. `PROBE_TIMEOUT_S`,
  `RECENT_HEARTBEAT_S`), not magic numbers. Avoid module-level mutable globals; keep caches in an instance or a function.
- **When two options are about equal, pick the simpler one** to maintain.
- **No hard-coded machine paths** (`C:/Users/...`, a workspace folder): paths come from arguments, the configuration or the
  environment.

## Supported systems
- **Officially supported:** Windows (x86-64) and Linux (x86-64), on the same level (ADR-0019). Every feature must work and be
  tested on both, or say where it does not exist yet.
- **Not officially supported (for now):** macOS, ARM, 32-bit and others. Keep what already works there, do not break it on
  purpose, but do not spend effort on them or block a change because of them.

## Engineering rules
- **Versions.** The package follows SemVer: patch for fixes and docs that do not change the output contract; minor for new
  commands, plugins, benchmark formats or compatible additions to the output; major for removing or renaming commands, or for
  breaking the contract after 1.0.0. The output contract (`contract.json` `version`) goes up whenever a field or type is added,
  removed or renamed, or the score formula or reference changes. Once a version is published, its fingerprint in
  `tests/guards/test_contract.py` is never overwritten: a change adds a new version. `inventory_schema` and
  `measurements_schema` go up only when that file's structure changes, together with the migration of stored files. The package
  is published (PyPI, since 0.1.0): every change to the contract is a new version, even before 1.0.0; between two releases the
  changes go together into the next version (an unreleased version's fingerprint may still be updated).
- **TDD, always.** Write the test first, run it alone and see it fail for the right reason (it must catch the known defect),
  then write the code and see it pass. Every test you add must actually run — a test that cannot fail is a defect.
- **Prove that the tests notice.** `python tests/mutants/mutants.py [text]` breaks the code on purpose, in a temporary copy, and
  expects a test to fail; the text chooses part of the mutants by file or by error. A change to a rule whose silent failure would hurt
  who uses the library (a result that is checked, a limit of memory, privacy, which chip is which) gets its mutant in that file: the
  right snippet, the broken one, the error it simulates and the tests that must notice it. Run the mutants of the files you touched
  before opening the PR. An escaped mutant means a missing test: write the test, never remove the mutant to get a clean run. The
  suite does not run the mutants; `tests/guards/test_mutants.py` only checks that their snippets still exist.
- **Tests live in three folders:** `tests/guards/` (guardrails, they run first; what each one protects is in the docstring of
  its file), `tests/unit/` (fake system data; most tests go here) and `tests/integration/` (the real machine; check format and
  self-checks only). A new test goes to the folder of its kind.
  `hw_ai_probe/smoke.py` is not part of the suite: it is the smoke test that ships in the package (`run smoke-test`, ADR-0045).
  `tests/smoke/rehearse.py --keep <folder>` rehearses a version on a machine (build, suite, smoke test) and removes what it made. A test leaves
  nothing behind: the temporary folder of the system is a folder of its own in each test (`tests/conftest.py`).
  A guard protects a promise that a machine can decide, that an innocent change elsewhere can break, and that nothing else
  catches (a behaviour test, the build, a CI job). A test that copies the text of a doc, the YAML or `pyproject.toml` is not a
  guard: wording and headings are reviewed, not tested.
- **One branch per change, a PR to `main`.** `main` is protected: it takes no direct commit, push or force-push, and a change
  reaches it only through a PR with CI green (CI runs on every push and every PR; only the macOS job skips the pushes to
  branches other than `main`, because its runners queue). Create the branch from the updated `main`, with the kind and a short
  name in English (`fix/…`, `feat/…`, `docs/…`; `chore/version-X.Y.Z` for the PR that prepares a version: publishing uses the
  release tag, never a branch). Pushing, opening the PR and merging are decisions of the project owner (see Privacy and safety).
- **Never commit without reading the test results.** Run the whole suite (`python -m pytest tests -q`) before each commit and
  read the outcome; do not chain a commit after tests blindly.
- **Every benchmark self-checks.** A result always carries `checked` and `check` (e.g. the sha256 of what was copied or read
  back). There is no "unchecked" measurement: if a result cannot be verified automatically, design a check before shipping it.
- **Dates in UTC, ISO 8601 with seconds (`YYYY-mm-ddTHH:MM:SSZ`)** in every date the library writes (the measurements file
  and the run log). The format is `TIME_FORMAT` in `contract.py`; a measurements file written before the seconds, with minutes
  only, stays valid when read.
- **Language.** The code is in English: module, function, class and variable names, comments, docstrings, and everything a
  user or a machine sees (commands, help, errors, hints, JSON keys and values, package metadata). The project is moving to
  English as its first language, gradually: new documents for people are written in English (`docs/reference-machines/`); the
  ones still in Portuguese (README.md, the ADRs) stay in Portuguese until each one is moved over.
- **Console style:** see "Command style" below; new commands follow it exactly.
- **Three attempts.** When a fix does not work, try at most three times; then choose the best working option, move on and
  report what was left.
- **A small gain becomes an option.** An optimization with a small or no gain is not thrown away: it stays as an option that
  can be turned on, measured on each chip, so another machine can still profit from it.
- **Big changes get an independent review** (another agent that reads the code and the results without your conclusions)
  before they are presented as done.

## Command style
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
  - a measure ends with its unit: `_mb`, `_gb`, `_mhz`, `_c`, `_pct`, `_s`, `_gb_s`, `_mb_s`, `_tops`, `_ms`, `_tok_s` (the
    list that counts is `units` in `contract.json`; `memory_mb` is a memory size in every output: a device's, a usage row's, a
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

## Working environment
- Run the tests from the repository root: `python -m pytest tests -q -p no:cacheprovider` (the guards in `tests/guards/` run
  first).
- On Windows, write paths inside Python as `C:/...`, never `/c/...`: a Git Bash path inside Python creates a stray `C:\c` folder.
- Temporary files go to a scratch folder outside the repository and outside the user's home.
- Tools that look for their own instruction file (`CLAUDE.md`, `GEMINI.md`, `.github/copilot-instructions.md`) find a short
  pointer to this file; the rules live only here.
- **Reference machines** (`docs/reference-machines/`, in English): one file per machine where every command was run by hand and
  compared with what the documentation promises (hardware, versions, expected vs found, measured numbers, problems fixed or
  open); the folder README explains it and lists the steps. Validate a new machine with those steps and add its file and its row
  in the README; after a change that affects a machine already listed, run its commands again and update its file. Hardware
  models, versions and measured numbers only: no user, computer or home-folder names, serial numbers or real paths.

## Privacy and safety
- **No personal data in the repository or in the output.** No person, user or computer names, e-mails or home paths in files;
  the output replaces the user's home with `~` and omits user and host names (`common.sanitize`, covered by unit tests).
- **Authorship lives in two places only,** as in most open-source projects: the copyright line of LICENSE and the
  `authors`/`maintainers` lines of `pyproject.toml` (name only, no e-mail). Commits use the GitHub no-reply e-mail. Anywhere
  else (code, comments, docs, data, commit messages) a person's name is a leak.
- **Before each commit, the agent reviews the diff and the commit message** for: conversation (who asked, who reviewed,
  quotes), a person's name outside the two authorship places, e-mails other than the no-reply one, home paths
  (`C:\Users\<name>`, `/home/<name>`), the computer name, tokens or keys, and mentions of the programs that use the library.
  There is no test for this on purpose: a pattern test either misses the leak or rejects ordinary text, so it is a review step.
- **No secrets.** Never commit tokens, keys or passwords, and never ask anyone to paste one into a chat.
- **Processes:** never kill processes by name or by command line. Stop only processes you started, identified by PID and
  creation time.
- **Deleting:** never delete user data outright; send it to the Recycle Bin (or the OS trash), and only after the project owner
  decided. Show what would be deleted first.
- **Decisions that belong to the project owner:** deleting files, publishing (pushing, releasing, making a repository public),
  using cloud services, and matters of taste. Everything else that is proven by tests can go ahead, with a report.

## Workflow checklist for a change
1. Create the branch of the change from the updated `main`; read this file, the module you will touch and, in README.md, the
   part that describes what will change.
2. Write the failing test; run it alone; see it fail.
3. Write the code; run the test; run the whole suite.
4. Update README.md, docs/reference.md and the skill if behaviour or commands changed (`explain` text too): edit
   `hw_ai_probe/agent_skill.md` and copy it over `plugins/hw-ai-probe/skills/hw-ai-probe/SKILL.md` (a guard checks they are equal).
5. Add the change to CHANGELOG.md ("Unreleased"); if it is an architectural decision, write the ADR (or the ADR that
   supersedes the old one) and point to it from the code.
6. Commit with a message that says what changed and why, after reading the test results.
7. Report the delivery to the project owner:
   - what was run, with the literal counts it printed (passed, failed, skipped), and what was not run, with the reason;
   - what was checked (in the code, in a test, by running it, at the source), kept apart from what is an assumption;
   - what was found on the way and left as it was;
   - what the change needs outside the repository (an environment variable, a setting, a manual step);
   - the questions only the project owner can answer.

## Licenses
Our code: MIT (LICENSE), copyright holder the author and the hw-ai-probe contributors. Everything from third parties
that the library calls, discovers or tests with is listed in THIRD_PARTY_NOTICES.md with its license; adding a dependency or a
plugin for a new tool means adding its line there.
