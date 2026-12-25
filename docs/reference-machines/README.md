# Reference machines

Machines where every command of `hw-ai-probe` was run by hand and its output compared with what the documentation promises
(`help`, `explain <resource>`, README). One file per machine records the hardware, the versions, what each command was expected
to do, what it did, the measured numbers and the problems found (fixed or still open). It is the evidence that the library works
on that machine and the baseline to compare against when something changes.

The list aims to cover the whole range, from weak and old machines (old drivers, chips that current AI runtimes no longer
support, little RAM) to powerful ones: each class breaks the library in its own way. The class is a rough guide for the reader,
not something the library computes.

| Machine | Class | OS | Chips | Last validated |
|---|---|---|---|---|
| [i7-4500U · GeForce GT 740M · HD Graphics 4400](i7-4500u-gt-740m-hd-4400-windows-10.md) | low-end (2013 laptop) | Windows 10 | CPU, NVIDIA Kepler GPU, Intel integrated GPU | 2026-12-14 |
| [i7-6500U · GeForce 930M · HD Graphics 520](i7-6500u-930m-hd-520-ubuntu-26-04.md) | low-end (2016 laptop) | Ubuntu 26.04 | CPU, NVIDIA Maxwell GPU, Intel integrated GPU | 2026-12-14 |
| [Core Ultra 7 155H · GeForce RTX 4060 Laptop · Arc Graphics](core-ultra-7-155h-rtx-4060-laptop-arc-windows-11.md) | mid-high (2024 laptop) | Windows 11 | hybrid CPU, NVIDIA Ada GPU, Intel integrated GPU, Intel NPU | 2026-12-14 |
| [i7-11390H · GeForce MX450 · Iris Xe](i7-11390h-mx450-iris-xe-windows-11.md) | lower middle (2021 thin laptop) | Windows 11 | CPU with AVX-512 VNNI, NVIDIA Turing GPU without tensor cores, Intel integrated GPU | 2026-12-14 |
| [Xeon (family 6, model 173) · cloud virtual machine](xeon-family-6-model-173-cloud-vm-linux.md) | server CPU in a virtual machine (no GPU) | Linux | CPU with AMX and AVX-512 FP16 | 2026-12-13 |

## Adding or updating a machine

- One file per machine, named after its main chips and OS in lower case with hyphens (`<cpu>-<gpu>-<os>.md`), and one row in the
  table above.
- Only hardware models, versions and measured numbers: no user, computer or home-folder names, no serial numbers, no paths of a
  real machine (write `<folder>` or `~`).
- After a change that affects a machine already listed, run its commands again and update its file and its date here.
- Each file follows the same sections: Hardware, AI runtimes, Expected vs found, Measured, Declared capability, Problems found.

## How to validate a machine

Start with the smoke test, which covers the basics of the steps below by itself: `python tests/smoke/smoke.py --heavy`
(`--python <python>` when the library is in another environment, `--config <config.json>` for it to find your AI runtimes).
Every chip must give a result in each benchmark. A SKIP names the chips that this machine cannot measure and why: where their runtime
is installed, find out the reason before you accept it.

Run each command and compare the output with the expected behaviour; keep the writes in a scratch folder
(`HW_AI_PROBE_CONFIG=<scratch>/config.json`, so the `set` commands do not touch the real configuration).

1. Discovery: `version`, `help`, `api-resources`, `explain <resource>` for each resource, `completion powershell|bash`.
2. Inventory: `get devices -o wide`, `describe device <id>` for each device, `scan devices --file <scratch>/new/inv.json`.
3. Capability and usage: `get capability -o wide`, `get usage`.
4. Configuration: `get config`, `set backend-python <backend> <python>` (also an unknown backend and a missing Python),
   `set python-search <folder>`, `get skill --file <scratch>/skills/hw-ai-probe/SKILL.md`.
5. Benchmarks: `run benchmark memory`, `run benchmark disk --folder <scratch>/new/folder`, `run benchmark ai` (heavy: run it with
   the GPU idle). Install the AI runtimes the chips support, each in its own Python environment, and point the library to them
   (`set python-search <folder>`), so that `run benchmark ai` measures every chip it can.
6. Runs: write a log with `sentinel.Run` and `sentinel.watch_process` (one run that ends well, one that raises, one command that
   exits non-zero), then `get runs`, `get health` and `logs run <run>` on it.
7. Errors: an unknown option, a missing argument, an unknown device, run and resource. Each must print `error:` and `hint:` and exit
   with code 2 (`-o json`: `{"error", "hint"}`).
