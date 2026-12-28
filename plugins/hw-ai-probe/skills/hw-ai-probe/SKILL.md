---
name: hw-ai-probe
description: Vendor-agnostic inventory and live usage of a machine's AI hardware (CPU, GPUs, NPUs, memory, disks), the AI capability of each chip (declared and measured int8/fp16 TOPS, memory bandwidth, latency) with a score per chip and per machine, self-checked memory/disk benchmarks and run watchdogs, as JSON. Use it to learn what a machine has, how much AI each chip really delivers, which AI runtimes each device supports, what is busy right now, or whether a long run is stalled.
---

# hw-ai-probe

## When to use
- You need to know what hardware a machine has for AI: devices, memory, which runtimes (cuda, openvino, directml, vulkan, rocm,
  metal) can use each device, and what to install when none can.
- You need what is in use right now (memory, CPU, each GPU and NPU) before starting heavy work.
- You need a quick, verified number for memory or disk speed.
- You need to know how many jobs a chip takes at once, how much memory a card really gives, or how fast each chip does video and image
  work without AI.
- You need how much AI each chip delivers: declared vs measured TOPS (int8, fp16), memory bandwidth, latency, and a score per chip
  and for the machine.
- You are watching a long run and need to know if it is ok, failed, stalled or lost.
- You need to know whether a program of yours (a real model) runs on a chip, gives the right answer, and what it takes.

Not for: choosing where to run a task. That is the job of the program that uses the library (a scheduler,
for example).

## Install and check
1. If `hw-ai-probe` is not on `PATH` yet: `uv tool install hw-ai-probe` or `pipx install hw-ai-probe`; inside a virtual
   environment, `pip install hw-ai-probe`. Never `pip install` into the system Python. It needs Python 3.10 or newer; Windows and
   Linux on x86-64 are the supported systems (on any other, tell the user first).
2. If the command is not found right after installing, call it by its full path: `~/.local/bin/hw-ai-probe` on Linux,
   `$HOME\.local\bin\hw-ai-probe.exe` on Windows.
3. Check with something light: `hw-ai-probe version`, then `hw-ai-probe get devices -o json`. Never use `run benchmark ai` as an
   install test. To check the whole installation (about a minute, any machine): `hw-ai-probe run smoke-test -o json`; `SKIP` is something
   the machine does not have, not a failure.

## Ask the tool, not this file
The tool documents itself, for the version that is installed. This file only says what the tool cannot say about itself.
- `hw-ai-probe api-resources -o json`: every command, what it does and the options it takes.
- `hw-ai-probe explain <resource> -o json`: the meaning of every field of `devices`, `capability`, `usage`, `processes`, `device-processes`, `benchmark`, `runs`,
  `health`, `config`, `skill` or `smoke-test`. Run it before you interpret an output for the first time.
- If the tool and this file ever differ, the tool wins.

## How to use it
Always add `-o json` and read the data; the field names are stable.
- What the machine has: `hw-ai-probe get devices -o json` · `hw-ai-probe describe device gpu.0 -o json`
- What is busy now: `hw-ai-probe get usage -o json`
- Whether a program fits in memory: in the `memory` row, the smaller of `memory_mb - memory_used_mb` and `commit_available_mb` (when not
  null). On Windows the second can end with much RAM free. Who holds it: `hw-ai-probe get processes -o json` (it shows the names of the
  programs the user runs: do not send them elsewhere)
- Who uses each GPU and NPU: `hw-ai-probe get device-processes -o json`, or with a chip, `get device-processes npu.0`. `null` in
  `utilization_pct` is unknown, not idle. It also shows the names of the programs the user runs
- What each chip promises (fast, nothing runs on the chips): `hw-ai-probe get capability -o json`
- What each chip delivers (heavy): `hw-ai-probe run benchmark ai -o json` measures every chip, one at a time, with the AI runtimes
  installed in some Python; `run benchmark ai gpu.0 --backend cuda` measures one chip with one runtime. A chip that no runtime
  measures comes with `problem` and a `hint` that says what to install and how to point the library to it.
- How many jobs fit together on a chip (heavy): `hw-ai-probe run benchmark concurrency gpu.0 -o json`; with `--copies 2 --memory-mb
  3000`, whether two jobs of 3 GB do. The memory a card really gives: `run benchmark vram`. Work without AI: `run benchmark image` and
  `run benchmark video --folder <folder>` (needs ffmpeg; about 200 MB in the folder, only while it measures). `explain benchmark` says what each field means.
- Memory and disk speed: `hw-ai-probe run benchmark memory -o json` · `hw-ai-probe run benchmark disk --folder <folder> -o json`
- Whether a real program (a model, a script) works on a chip, and at what cost: `hw-ai-probe run benchmark custom gpu.0 --input <file>
  --expected <file> --compare words --min-similarity-pct 90 -o json -- python <program.py> --device '{cuda}'`. It runs the program once;
  `checked` is true only when the program ended well and its answer matched. The chip is a request: the program must use the
  name it gets (`{device}`, `{cuda}`, `{openvino}`…, or the `HW_AI_PROBE_DEVICE…` variables), and the row of the chip in `usage` shows whether
  it did. Quote the braces in PowerShell.
- Runs being watched: `hw-ai-probe get runs --log <runs.jsonl> -o json` · `hw-ai-probe get health --log <runs.jsonl> -o json` ·
  `hw-ai-probe logs run <name> --log <runs.jsonl>`
- Runtimes that live in other Python environments: `hw-ai-probe get config -o json` · `hw-ai-probe set python-search <folder>` ·
  `hw-ai-probe set backend-python <backend> <python>`

On an error the exit code is 2 and the JSON is `{"error": "...", "hint": "..."}`: follow the hint. Exit code 1 is an unexpected
failure or, in `run smoke-test`, a check that failed.

Nothing is written unless you pass `--file`, `--folder` or `--log`, or use the two `set` commands (they write the library
configuration, shown by `get config`).

## Watching a run
No command writes the run log: the program that runs writes it through the Python API, with the package installed in that
program's environment (`from hw_ai_probe import sentinel`).
- A command: `sentinel.watch_process("<runs.jsonl>", "<name>", ["python", "train.py"], expected_s=60, timeout_s=600)`
- A Python block: `with sentinel.Run("<runs.jsonl>", "<name>", device="gpu.0", expected_s=30) as run: run.heartbeat("batch 1/4")`
- `<name>` is the id of the run: it goes in every event, and `get runs <name> --log <runs.jsonl>` shows that run. Give each run its own
  (a UUID, for example): two uses of the same one in a log are read as a single run.
- To keep the memory peak of the run, add `memory=run_memory.watcher(inventory.collect())` to either one (`from hw_ai_probe import
  inventory, run_memory`): `process_memory_mb` (RAM) and `device_memory_mb` (the chip given in `device`).

To run a benchmark from a Python program that must not hang with the chip, use `benchmark_process.run("ai", ["gpu.0"], {"seconds": 1},
timeout_s=900)` (`from hw_ai_probe import benchmark_process`): the result of `-o json`, or an `Error` with a hint, also past the limit.

To know which NVIDIA card each process is in, use `gpu_usage.read_now(inventory.collect())["processes"]` (`from hw_ai_probe import
gpu_usage, inventory`): `device` is `gpu.0`, `gpu.1`…, and a process in two cards has a row for each.

Then read it with `get runs`, `get health` and `logs run`.

The same API keeps a file of measurements per task and device (`measurements.load`, `register`, `write`); it has no command
either. Its format and its functions are in `python -c "import hw_ai_probe.measurements as m; help(m)"`.

## Reading the data without mistakes
- Devices go by type (`cpu.0`, `gpu.0`, `npu.0`), never by brand; `gpu.0` is the GPU with the most dedicated memory.
- `null` means not reported or unknown, never zero.
- `checked: false`: the measurement failed its own check. Do not use its number; `check` says why.
- `problem` says what went wrong and `hint` what to do next; a device with `backends: []` has in `hint` what to install.
- Warnings (`warnings` in `scan devices`; `warning: …` lines on stderr in `get devices` and `get usage`) mean a system source
  failed or came back empty, which is common in a sandbox. The picture is incomplete: do not conclude that a device is absent
  or idle.
- Compare chips by the measured numbers, not the declared ones, and only under the same `power_source` and `power_profile`.
- On Windows, measure with the screen on: in modern standby (screen off, programs still running) an integrated GPU may show 0% usage
  under full load, and jobs that share a GPU may run slower. `screen_state` in the result says how it was measured.
- A name means the same thing in every command: a measure ends with its unit (`memory_mb`, `_gb_s`, `_tops`), a count with
  `_count`, a time with `_at` (ISO 8601 UTC with `Z`), and `device` points to a device.

## Rules
- Measure only; never decide placement here.
- Ask the user before: installing anything (Python, uv, pipx, PyTorch, OpenVINO, ONNX Runtime with DirectML, `wgpu`), writing
  the library configuration (the two `set` commands), editing the shell profile (Tab completion) and running `run benchmark ai`,
  `concurrency`, `vram`, `image` or `video` (they heat every chip, one at a time: about 1 min each on a current machine, several
  minutes on a weak GPU; run them with the GPU otherwise idle). `run benchmark custom` runs the program it is given, with your permissions: ask before running one the user did not
  give you.
- Do not paste or store user, host or home-folder names; the output already hides them (`~`).
- To install this skill for an agent tool, with no network: `hw-ai-probe get skill --file <skills folder>/hw-ai-probe/SKILL.md`
  (it writes only there, and overwrites the file: ask first if it already exists).
