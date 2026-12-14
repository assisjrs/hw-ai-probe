# Reference machines

Machines where every command of `hw-ai-probe` was run by hand and its output compared with what the documentation promises
(`help`, `explain <resource>`, README). Each section records the hardware, the versions, what each command was expected to do,
what it did, the measured numbers and the problems found (fixed or still open). It is the evidence that the library works on that
machine and the baseline to compare against when something changes.

Only hardware models, versions and measured numbers go here: no user, computer or home-folder names, no serial numbers, no
paths of a real machine (write `<folder>` or `~`).

## How to validate a machine

Run each command and compare the output with the expected behaviour; keep the writes in a scratch folder
(`HW_AI_PROBE_CONFIG=<scratch>/config.json`, so the `set` commands do not touch the real configuration).

1. Discovery: `version`, `help`, `api-resources`, `explain <resource>` for each resource, `completion powershell|bash`.
2. Inventory: `get devices -o wide`, `describe device <id>` for each device, `scan devices --file <scratch>/new/inv.json`.
3. Capability and usage: `get capability -o wide`, `get usage`.
4. Configuration: `get config`, `set backend-python <backend> <python>` (also an unknown backend and a missing Python),
   `set python-search <folder>`, `get skill --file <scratch>/skills/hw-ai-probe/SKILL.md`.
5. Benchmarks: `run benchmark memory`, `run benchmark disk --folder <scratch>/new/folder`, `run benchmark ai` (heavy: run it with
   the GPU idle).
6. Runs: write a log with `sentinel.Run` and `sentinel.watch_process` (one run that ends well, one that raises, one command that
   exits non-zero), then `get runs`, `get health` and `logs run <run>` on it.
7. Errors: an unknown option, a missing argument, an unknown device, run and resource. Each must print `error:` and `hint:` and exit
   with code 2 (`-o json`: `{"error", "hint"}`).

## Intel Core i7-4500U · GeForce GT 740M · HD Graphics 4400 (Windows 10)

Validated on 2026-12-14 with hw-ai-probe 0.3.1 plus the fixes listed below (unreleased at the time), installed from a clone with
`uv tool install --editable`, on Python 3.13.18. No AI runtime installed (no PyTorch, OpenVINO or ONNX Runtime).

### Hardware

| Part | Model | Notes |
|---|---|---|
| OS | Windows 10 Pro, build 19044, x86-64 | |
| CPU (`cpu.0`) | Intel Core i7-4500U @ 1.80 GHz (Haswell) | 2 cores, 4 threads, 4 MB cache; up to AVX2, FMA, F16C |
| GPU (`gpu.0`) | NVIDIA GeForce GT 740M, PCI `10de:1292` | 2048 MB DDR3, 64-bit; compute capability 3.5 (Kepler GK208, 2 SMs at 1032.5 MHz); PCIe 3.0 x8; driver 369.09 (Windows 21.21.13.6909), a pre-DCH driver: `nvidia-smi` lives in `Program Files\NVIDIA Corporation\NVSMI`, outside PATH, and has no `compute_cap` field |
| GPU (`gpu.1`) | Intel HD Graphics 4400, PCI `8086:0a16` | reported by Windows as "Intel(R) HD Graphics Family"; shared memory; driver 20.19.15.4835 |
| RAM | 2 × 4 GB DDR3-1600 | 8096 MB visible; 25.6 GB/s declared |
| Disk | ADATA SU650, 240 GB | SATA SSD |

### Expected vs found

| Command | Expected | Found |
|---|---|---|
| `version`, `help`, `api-resources` | name, version, every verb and resource | as expected (0.3.1; 13 commands plus the built-in ones) |
| `explain capability`, `explain <unknown>` | the meaning of each field; an unknown resource is an error with a hint | as expected |
| `completion powershell` | a Tab-completion script for `hw-ai-probe` and `hw` | as expected |
| `get devices -o wide` | `cpu.0`, `gpu.0` (the card with the most dedicated memory), `gpu.1`; the NVIDIA card with `cuda` | before the fix: `gpu.0` with no backend and the hint "install the NVIDIA driver" (the driver was installed). After: `cuda:0`, `precisions: fp32` |
| `describe device <id>` | every field of the device; an unknown id is an error | as expected |
| `scan devices --file <new folder>/inv.json` | the inventory written, missing folders created | as expected (3 devices, `warnings: []`) |
| `get capability` | declared TOPS, bandwidth and AI memory per chip, with the source | before the fixes: `gpu.0` empty; `gpu.1` with a bandwidth but `declared_source: null`. After: see the table below |
| `get usage` | memory, CPU and each GPU now | as expected; `gpu.0` temperature only after the fix (it comes from `nvidia-smi`) |
| `get config`, `set backend-python`, `set python-search` | reads and writes the configuration; an unknown backend or a missing Python is an error with a hint | as expected |
| `get skill --file <path>` | the skill written, missing folders created | as expected |
| `run benchmark memory` | GB/s of a checked copy | as expected (below) |
| `run benchmark disk --folder <new folder>` | MB/s of a checked write and unbuffered read; the folder created | before the fix: `folder not found`. After: as expected (below) |
| `run benchmark ai` | each chip measured by a runtime, or a row that says what to install | no runtime, so nothing measured: every row has `problem` and `hint` (expected on this machine); the hint for `gpu.0` pointed to the driver before the fix and to PyTorch after |
| `get runs`, `get health`, `logs run` | the state of each run; `out_of_memory` and `nonzero_exit` classified | as expected |
| errors (unknown option, missing argument, unknown device, run or resource) | `error:` + `hint:`, exit code 2 | as expected |

### Measured

| Benchmark | Result |
|---|---|
| `run benchmark memory` (128 MB block, 4 threads) | 4.49 GB/s copy (8.99 GB/s read + write), checked |
| `run benchmark disk` (64 MB file, SATA SSD) | 68.3 MB/s write (with fsync), 457.5 MB/s read (unbuffered), checked |
| `run benchmark ai` | not measured: no AI runtime installed |

### Declared capability (after the fixes)

| Device | int8 TOPS | fp16 TOPS | Bandwidth GB/s | AI memory MB | Source |
|---|---|---|---|---|---|
| `cpu.0` | 0.23 | 0.11 | 25.6 | 8096 | estimate from cores × base clock × instructions; bandwidth from the RAM |
| `gpu.0` | — | 0.79 | 14.4 | 2048 | driver: SM count × clock × the Kepler per-SM rate (fp16 runs as fp32) |
| `gpu.1` | — | — | 25.6 | 4048 | bandwidth from the RAM |

### Problems found

Fixed (see CHANGELOG.md, "Não lançado"):

- `run benchmark disk --folder` refused a folder that did not exist yet; it now creates it.
- `nvidia-smi` of pre-DCH drivers (in `Program Files\NVIDIA Corporation\NVSMI`) was not found: the card had no `cuda` backend, no
  declared bandwidth, no temperature and a hint to install the driver it already had.
- Kepler (compute capability 3.x) was missing from the per-SM rate table: no declared TOPS.
- `declared_source` was `null` when the bandwidth came from the system RAM (integrated GPU without a runtime).

Open:

- `gpu.0` has no `instructions` (`sm_35`): this `nvidia-smi` has no `compute_cap` field, although the driver API reports 3.5.
- The hint for `gpu.1` suggests OpenVINO; whether current OpenVINO releases still support this GPU generation (Haswell, Gen7.5)
  was not checked.
- The measured part (`run benchmark ai`) is still open on this machine: it needs a runtime that supports these chips (a PyTorch
  build with `sm_35` for the GT 740M, OpenVINO for the CPU).
