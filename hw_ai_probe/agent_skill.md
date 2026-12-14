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
- You need how much AI each chip delivers: declared vs measured TOPS (int8, fp16), memory bandwidth, latency, and a score per chip
  and for the machine (`get capability`, `run benchmark ai`).
- You are watching a long run and need to know if it is ok, failed, stalled or lost.
Not for: choosing where to run a task or running AI models — that is the job of the program that uses the lib (a scheduler, for example).

## How to use it
1. Install (if `hw-ai-probe` is not on `PATH` yet): `uv tool install hw-ai-probe` / `pipx install hw-ai-probe` / `pip install hw-ai-probe` (or directly from GitHub: `pip install "git+https://github.com/assisjrs/hw-ai-probe.git"`).
2. Discover: `hw-ai-probe api-resources -o json` (every command of this version) and `hw-ai-probe explain <resource> -o json` (what each
   field means). The tool documents itself; trust it over this file if they ever differ.
3. Always add `-o json` and read the data; field names are stable.
4. Typical calls:
   - `hw-ai-probe get devices -o json` · `hw-ai-probe describe device gpu.0 -o json`
   - `hw-ai-probe get usage -o json` (memory, cpu.0, each GPU/NPU: utilization, memory, temperature_c, clock_mhz; null = not reported)
   - `hw-ai-probe run benchmark memory -o json` · `hw-ai-probe run benchmark disk --folder <folder> -o json` (a missing folder is created and kept)
   - `hw-ai-probe get capability -o json` (declared AI capability per chip, fast) · `hw-ai-probe run benchmark ai -o json` (measured, ~1 min;
     heavy on every chip, one at a time: avoid running it while other programs use the GPU; `run benchmark ai gpu.0 --backend cuda`
     measures one chip with one runtime). The runtimes that measure: `cuda` (PyTorch), `openvino`, `directml` (ONNX Runtime with
     DirectML: any GPU on Windows, including old ones the others no longer support; several minutes on a weak GPU), and `vulkan`
     (wgpu: the memory bandwidth of any GPU with a Vulkan driver, no TOPS and so no score; `checked` covers what it measures, and
     the row's `hint` says which runtime would give it TOPS and a score)
   - `hw-ai-probe get health --log <runs.jsonl> -o json` · `hw-ai-probe logs run <name> --log <runs.jsonl>`
   - `hw-ai-probe get config -o json` · `hw-ai-probe set python-search <folder>` (backends living in other Python environments)
5. On error the exit code is 2 and the JSON is `{"error": "...", "hint": "..."}`: follow the hint.
6. To install this skill for an agent tool without network access: `hw-ai-probe get skill --file <skills folder>/hw-ai-probe/SKILL.md`
   (it writes only there); `hw-ai-probe get skill` prints it.

## Reading the data correctly
- Devices are by type (`cpu.0`, `gpu.0`, `npu.0`), never by brand; `gpu.0` has the most dedicated memory.
- `identified: false`: the OS did not say what the device is; read `raw`. `memory_mb: null` means unknown, not zero.
- PCIe link: `max_pcie_generation`/`max_pcie_lane_count` in the inventory (what the chip supports; the board may wire fewer),
  `pcie_generation`/`pcie_lane_count` now in `get usage` (lower when idle; a card stuck at x1 or x4 under load loads models slowly
  and suffers with offload).
- `backends: []`: no AI runtime can use the device yet; `hint` says what to install. A GPU whose only backend is `vulkan` (it
  measures the bandwidth only) has a `hint` too: the runtime that would give it TOPS and a score.
- A benchmark with `checked: false` failed its own check: do not use its number.
- AI capability: `declared_*` is what the chip promises (peak, dense); `int8_tops`, `fp16_tops`, `memory_bandwidth_gb_s` are measured
  and checked (null = not measured or the check failed; see `check`, `problem`, `hint`). `score` per chip: 1000 = a chip with
  10 TOPS, 100 GB/s and 8 GB for AI (the `reference` in the output); no ceiling. `machine.best_score` is what one job alone reaches,
  `machine.total_score` the sum per memory domain (each dedicated card, plus the best of CPU, integrated GPU and NPU, which share the
  RAM). `power_source` says ac or battery (on battery a laptop measures 30-60% less); `power_profile` the power plan or profile the
  clocks followed (on Windows the plan only, not the Windows 11 power mode slider); each chip has `peak_temperature_c` and `peak_cpu_temperature_c` (a chip near its limit slows down). Compare chips
  by the measured numbers, under the same power source and profile.
- `llm_<N>b_int4_tok_s`: the ceiling of tokens/s for an N-billion-parameter LLM in int4 on that chip (the highest checked bandwidth of
  that runtime — including `int4 LLM decode` when higher than `memory_bandwidth_gb_s` — ÷ weights; one user, whole model in that
  chip memory with 1 GB left for context and runtime; real programs reach ~60–85%; null = does not fit, or no checked bandwidth).
  N comes from 0.5, 1, 1.5, 3, 7, 14, 32, 70, 120, 235, 405, 671 (0.5 is written `0_5`: `llm_0_5b_int4_tok_s`), and each chip has only
  its band of three: the largest sizes that fit its memory (the three smallest when fewer fit). A size missing from a chip is outside
  its band, not an error.
  `tests` lists every test of every runtime (shape, precision, throughput_tops = many requests at once, latency_ms = one
  request alone, error_pct, checked): use it to see which shape and
  which runtime suit a chip (a chip's tops are its best checked test; its runtime is the fully checked one with the best score; `fp16_runs_as` says whether
  its fp16 really ran in fp16).
- `warnings` in `scan devices` (or `warning: …` lines on stderr from `get devices`) mean a system source failed or came back empty
  (common in sandboxes that block WMI): the picture is incomplete — do not conclude a device is absent; follow the hint.
- Field names mean the same thing in every command: a measure ends with its unit (`memory_mb` is always a memory size), a count
  ends with `_count`, a time ends with `_at` (ISO 8601 UTC with `Z`), `device` points to a device, `problem` + `hint` say what is
  wrong and what to do. Every field, type and null rule is in `hw_ai_probe/contract.json`.
- Nothing is written unless you pass `--file`, `--folder` or `--log`, or use `set backend-python` / `set python-search` (they write
  the library configuration file, shown by `get config`).

## Rules
- Measure only; never decide placement here. Heavy benchmarks warm every chip, so run them when the GPU is otherwise idle.
- Do not paste or store user, host or home-folder names; the output already hides them (`~`).

## More
The full guide for agents (every resource, data schemas, errors, limits) is Part 2 of `README.md` in this repository
(Portuguese).
