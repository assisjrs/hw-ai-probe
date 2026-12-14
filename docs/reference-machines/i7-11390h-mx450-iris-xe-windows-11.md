# Intel Core i7-11390H · GeForce MX450 · Iris Xe Graphics (Windows 11)

A reference machine (see [the README](README.md) for what this is and how it was validated). Validated on 2026-12-14 with
hw-ai-probe 0.3.1 plus the fixes listed below (unreleased at the time), installed from a clone in a virtual environment
(`pip install -e`), on Python 3.13.18. The commands affected by the later unreleased changes on `main` (among them the Vulkan
bandwidth, ADR-0024, and the runtime hints) were run again with this branch merged with them, and `run benchmark ai` was run
in full a second time (below).

Why it is a reference: a thin laptop from 2021, the lower middle of the range. It has three chips that all run AI, each through
more than one runtime: a Tiger Lake CPU with AVX-512 VNNI, an entry-level NVIDIA card of the Turing family *without* tensor cores
(the same compute capability, 7.5, as the RTX 20 series, which have them), and an Intel integrated GPU that OpenVINO and DirectML
both measure; Vulkan measures the bandwidth of both GPUs. OpenVINO also lists the NVIDIA card (through OpenCL). The NVIDIA card runs hot and slows its clock while it is measured.

## Hardware

| Part | Model | Notes |
|---|---|---|
| OS | Windows 11 Home, build 26300, x86-64 | |
| CPU (`cpu.0`) | Intel Core i7-11390H (Tiger Lake H35) | 4 cores, 8 threads, 12 MB cache; up to AVX-512 (F, VNNI), AVX2, FMA, F16C. The name says 3.40 GHz; Windows reports a base clock of 2918 MHz, which the declared estimate uses |
| GPU (`gpu.0`) | NVIDIA GeForce MX450, PCI `10de:1f97` | 2048 MB GDDR5, 64-bit at 3501 MHz; compute capability 7.5 (TU117: 14 SMs at 1575 MHz, no tensor cores, 512 KB L2); PCIe 4.0, the chip goes up to x16 but the link runs x4; driver 610.60 (Windows 32.0.16.1060) |
| GPU (`gpu.1`) | Intel Iris Xe Graphics, PCI `8086:9a49` | 96 execution units; shared memory; driver 32.0.101.7088 |
| RAM | 2 × 8 GB DDR4-3200 | 16123 MB visible; 51.2 GB/s declared |
| Disk | ADATA SM2P41C3, 512 GB | NVMe SSD |

## AI runtimes

Each runtime in its own Python 3.13 environment, all in one folder (`set python-search <folder of the environments>`).

| Runtime | What it sees here |
|---|---|
| PyTorch 2.14.1 with CUDA 12.6 (`--index-url .../whl/cu126`, the build the library's hint names) + NumPy 2.5.5 | the MX450 (`cuda:0`) |
| OpenVINO 2026.5.1 + NumPy 2.5.5 | the CPU, the Iris Xe (`GPU.0`) and the MX450 (`GPU.1`, through OpenCL: OpenVINO's GPU plugin is made for Intel GPUs, and on the MX450 it is very slow, see below) |
| ONNX Runtime 1.24.4 with DirectML + NumPy 2.5.5 + ONNX 1.23.2 | both GPUs (`directml:0` the Iris Xe, `directml:1` the MX450). Unlike the 2013 reference machine, int8 (`MatMulInteger`) gives the right result on both: the rows are fully checked |
| wgpu 0.33.0 + NumPy 2.5.5 (installed for the second run) | both GPUs through Vulkan (`vulkan:0` the Iris Xe, `vulkan:1` the MX450, from the drivers); bandwidth only (ADR-0024) |

## Expected vs found

| Command | Expected | Found |
|---|---|---|
| `version`, `help`, `api-resources` (also `-o json`) | name, version, every verb and resource | as expected (0.3.1; 13 commands plus the built-in ones) |
| `explain <resource>` for each resource and alias, `explain <unknown>`, `explain` alone | the meaning of each field; errors with a hint | as expected (devices 37 fields, benchmark 73, health 20…) |
| `completion powershell`, `completion bash`, `completion zsh`, `completion` alone | a Tab-completion script for `hw-ai-probe` and `hw`; an unknown or missing shell is an error | scripts as expected; in PowerShell 7 and in Git Bash (`source <(hw-ai-probe completion bash)`) Tab completes verbs, resources, names, options and formats. In Windows PowerShell 5.1 the options after a `-` do not complete: that shell does not call a native completer for a word that starts with `-` (now said in the README). Before the fixes, `completion` alone said `unsupported shell: ` (an empty name), and `run benchmark disk -<Tab>` offered the options of every benchmark (`--backend`, `--seconds`), which `disk` then refused; after: `missing shell`, and each benchmark offers its own options (checked in PowerShell 7 and Git Bash) |
| `get devices` (`table`, `wide`, `json`, `--no-headers`, by id) | `cpu.0`, `gpu.0` (the card with the most dedicated memory), `gpu.1`; backends of each | as expected: `gpu.0` with `cuda:0, directml:1, openvino:GPU.1, vulkan:1`, `gpu.1` with `directml:0, openvino:GPU.0, vulkan:0`, `cpu.0` with `openvino:CPU`. Before the fixes, `cpu.0` changed `shared_memory` from `false` to `true` when OpenVINO was configured (fixed here and, the same way, on `main`). With no runtime configured, before the merge `run benchmark ai gpu.1` told the Iris Xe (listed only by `vulkan`) to `install cuda or directml or openvino`; after it (the hint names only the runtimes that can measure the chip, and Vulkan measures its bandwidth): `install wgpu and NumPy ... set backend-python vulkan`. `get devices` gives the Iris Xe no `hint` then, because Vulkan counts as a backend |
| `describe device <id>` for each device, unknown id, no id, two ids | every field of one device; errors with a hint | before the fix, `describe device gpu.0 gpu.1` showed `gpu.0` and dropped `gpu.1` (exit 0); after: an error with a hint |
| `scan devices`, `--file <new folder>/inv.json`, `--file` without a path, `--file <folder>` | the inventory (memory modules, disks, audio), written where told, missing folders created | as expected (3 devices, 2 DDR4 modules, 1 NVMe, 3 audio devices, `warnings: []`) |
| `get capability` (`wide`, by id, unknown id) | declared TOPS, bandwidth and AI memory per chip, with the source | before the fix: the MX450 at 45.16 int8 / 22.58 fp16 TOPS, the tensor-core rate it does not have; after: 11.29 / 5.64 (table below) |
| `get usage` (`wide`, by id, unknown id) | memory, CPU and each GPU now | as expected; `gpu.0` with temperature, clock and the PCIe link now (gen 4, x4); `cpu.0` temperature `null`, because this firmware exposes no ACPI thermal zone (PDH and WMI have none), so every `peak_cpu_temperature_c` is `null` too |
| `get config`, `set backend-python` (unknown backend, a backend without a module, missing Python, a Python without the module, one word, three words), `set python-search` (missing folder, none, `--add`) | reads and writes the configuration; errors with a hint | as expected, except three words: `set backend-python openvino C:\Program Files\...\python.exe` (a path with a space, unquoted) said `missing backend or python`; after the fix it says it got three words and asks for quotes |
| `get skill`, `--file <new folder>/SKILL.md` | the skill, written where told | as expected (the written file equals `agent_skill.md`) |
| `run benchmark memory` (default, `--size-mb 32 --file`) | GB/s of a checked copy; a note under 8× the CPU cache | as expected (below; 32 MB: 3.6 GB/s with the note asking for 96 MB or more) |
| `run benchmark disk --folder <new folder>` (also `--size-mb 1024`) | MB/s of a checked write and unbuffered read; the folder created | as expected (below) |
| options and names of `run benchmark` (another benchmark's option, a device for memory, `--size-mb 0`, unknown or missing benchmark; `ai` with a wrong `--backend`, `cpu.0 --backend cuda`, bad `--seconds`, unknown device, `--file` onto a folder) | `error:` + `hint:`, exit code 2, before measuring | as expected |
| `run benchmark ai` | each chip measured by each runtime that sees it; the fully checked runtime with the best score counts; Vulkan adds the bandwidth of each GPU | all three chips measured and checked in 986 s, and again in 910 s after the merge, with the Vulkan bandwidth of both GPUs in `tests` (below). The CUDA `check` said `sizes above twice the 0 MB L2` (512 KB rounded down); after the fix, `0.5 MB` |
| `get runs`, `get health`, `logs run` (also `--follow`, `-o json`, two runs) | the state of each run; `out_of_memory` and `nonzero_exit` classified; temperatures with `sensors`; a run whose process died becomes `lost` | as expected: a run with `sensors=usage.temperatures` kept its own time (1.3 s of 5.0 s of wall time, the rest was reading sensors) and the `gpu.0` peak (63 °C); `MemoryError` → `out_of_memory`; a command that printed `working` and exited with 3 → `nonzero_exit`, `exit code 3: working`. A process killed without an end event stays `running` for 60 s after its last sign of life and then becomes `lost` (by design, `RECENT_HEARTBEAT_S`); `logs run --follow` waits for that and exits with code 2. Before the fix, `logs run a b` showed `a` and dropped `b` (exit 0); after: an error with a hint |
| errors (unknown option, missing argument, unknown device, run, resource, benchmark) | `error:` + `hint:`, exit code 2 (`-o json`: `{"error", "hint"}`) | as expected |

## Measured

On 2026-12-14, on AC power with the battery at 100%, the `balanced` Windows power plan. In its first full run (before the merge, without
Vulkan; the second run is further below), `run benchmark ai` measured every chip with every runtime that sees it (986 s); while it ran, the MX450 reached 79 °C with its clock at 1020–1395 MHz (of 2100) and
`nvidia-smi` showing the software thermal slowdown active.

| Benchmark | Result |
|---|---|
| `run benchmark memory` (128 MB block, 8 threads) | 12.6 GB/s copy (25.1 GB/s read + write), checked |
| `run benchmark disk` (256 MB file, NVMe SSD) | 213 to 855 MB/s write (with fsync) over five runs, 310 MB/s with a 1 GB file; 1741 to 2448 MB/s read (unbuffered); all checked. The write moves with the SSD's own cache and the real-time antivirus (on), not with the library |
| `run benchmark ai`, `cpu.0` (OpenVINO) | 0.66 TOPS int8, 0.22 TOPS fp16 (runs as fp32), 22.9 GB/s bandwidth (128 MB), 15.6 GB/s of int4 weights; 13.9, 5.9 and 3.0 tok/s for 3B, 7B and 14B int4; score 258; checked |
| `run benchmark ai`, `gpu.0` (CUDA, the best of three runtimes) | 2.73 TOPS int8, 0.46 TOPS fp16, 50.0 GB/s bandwidth (512 MB), 5.0 GB/s transfer from RAM; 181.8, 90.9 and 60.6 tok/s for 0.5B, 1B and 1.5B int4; score 241; peak 79 °C; checked |
| `run benchmark ai`, `gpu.1` (OpenVINO, the better of two runtimes) | 1.91 TOPS int8, 0.81 TOPS fp16, 17.5 GB/s bandwidth (64 MB), 20.9 GB/s of int4 weights; 25.3, 12.7 and 5.4 tok/s for 1.5B, 3B and 7B int4; score 278; checked |
| machine | best score 278 (`gpu.1`), total 519 (`gpu.0` plus the best of the RAM domain); 5.3 TOPS int8 and 1.49 TOPS fp16 in all, against 22.88 and 10.69 declared (after the fix) |

Per test and runtime (each checked against a CPU reference):

| Test | `cpu.0` OpenVINO | `gpu.0` CUDA | `gpu.0` DirectML | `gpu.0` OpenVINO | `gpu.1` OpenVINO | `gpu.1` DirectML |
|---|---|---|---|---|---|---|
| matmul 4096 fp16 | 0.18 (fp32) | 0.33 | 0.28 | 0.00091 (fp32) | 0.71 | 0.18 |
| matmul 4096 int8 | 0.66 | 2.31 | 0.79 | 0.0068 | 0.76 | 0.083 |
| matmul LLM prefill fp16 | 0.17 (fp32) | 0.26 (512x8192) | 0.27 | 0.0008 (fp32) | 0.72 | 0.21 |
| matmul LLM prefill int8 | 0.65 | 2.73 (512x8192) | 0.79 | 0.0055 | 0.71 | 0.11 |
| conv3x3 512ch 28x28 fp16 | 0.22 (fp32) | 0.46 (batch 8) | 0.86 | 0.06 (fp32) | 0.81 | 0.78 |
| conv3x3 512ch 28x28 int8 | 0.61 | — | — | 0.062 | 1.91 | — |
| attention 32 heads x 512 x 128 fp16 | 0.14 | 0.45 (batch 8) | — | 0.059 (fp32) | 0.3 | — |
| matrix x vector, best size | 22.9 GB/s (128 MB) | 50.0 GB/s (512 MB) | 48.5 GB/s (512 MB) | 10.1 GB/s (64 MB; 256 and 512 MB failed the check) | 17.5 GB/s (64 MB) | 19.5 GB/s (256 MB) |

TOPS unless marked; "(fp32)" where the runtime ran the fp16 test in fp32. On `gpu.0`, the fp16 accumulation mode of CUDA gave
0.30–0.33 TOPS: the same on the 4096 matmul, up to 15% more on the others (0.30 against 0.26 on the prefill). The two runtimes that
measure the MX450 well agree on its fp16 (0.28 and 0.33 TOPS for the 4096 matmul) and its bandwidth (48.5 and 50.0 GB/s, 87–89% of
the declared 56 GB/s); its int8 by CUDA is about three times its DirectML one (2.31 against 0.79 on the 4096 matmul). OpenVINO
reaches the MX450 only through OpenCL and is 325 to 500 times slower there on the matmuls (151.8 s for one fp16 matmul 4096) and
about 8 times on the fp16 convolution.

Run again after the fixes, `run benchmark ai gpu.0 --backend cuda` took 293 s and gave 2.77 TOPS int8, 0.46 fp16 and 50.2 GB/s
(score 242, peak 77 °C), against the new declared 11.29 and 5.64, with the check reading `sizes above twice the 0.5 MB L2`.

### Second full run, after merging `main`

The same conditions (AC power, `balanced` plan), with wgpu installed so that Vulkan measures too; 910 s, everything checked.

| Chip (runtime kept) | int8 TOPS | fp16 TOPS | Bandwidth GB/s | int4 LLM tok/s | Score | First run |
|---|---|---|---|---|---|---|
| `cpu.0` (OpenVINO) | 1.03 | 0.29 (fp32) | 40.8 (64 MB) | 24.7 (3B), 10.6 (7B), 5.3 (14B) | 353 | 0.66, 0.22, 22.9; 258 |
| `gpu.0` (CUDA) | 2.77 | 0.55 | 50.4 (512 MB) | 183.3 (0.5B), 91.6 (1B), 61.1 (1.5B) | 250 | 2.73, 0.46, 50.0; 241 |
| `gpu.1` (OpenVINO) | 1.86 | 0.71 | 16.8 (64 MB) | 25.1 (1.5B), 12.5 (3B), 5.4 (7B) | 267 | 1.91, 0.81, 17.5; 278 |
| machine | 5.66 | 1.55 | | | best 353 (`cpu.0`), total 603 | best 278 (`gpu.1`), total 519 |

- **Vulkan bandwidth (matrix × vector in fp32):** MX450 41.4 GB/s at 256 MB and 45.0 at 512 MB (CUDA: 47.6 and 50.4); Iris Xe
  35.8 and 39.5, more than twice what OpenVINO (16.8) and DirectML (18.8) measure on the same chip. Each chip keeps the runtime that
  measured its compute, so the Iris Xe row keeps OpenVINO's 16.8 GB/s and the Vulkan figures stay in `tests` (ADR-0024).
- **The CPU measured much more than in the first run** (int8 1.03 against 0.66 TOPS, bandwidth 40.8 against 22.9 GB/s), which made
  it the best chip of the machine. Nothing in the merged code changes the CPU tests, and the power plan was the same. In the
  same run, the Iris Xe matmuls came out lower (OpenVINO fp16 0.41 against 0.71 TOPS) while its convolutions held. The CPU and
  the Iris Xe share one package and its power limit; the cause of the difference between the runs was not determined.
- The MX450 was cooler (peak 75 °C) and a little faster in fp16 (0.55 against 0.46 TOPS); OpenVINO through OpenCL was again 325 to
  500 times slower than CUDA on the matmuls.

Measured against declared (first run, declared after the fix): `cpu.0` reaches 22% of its int8 and 29% of its fp16 estimate and 45% of the RAM
bandwidth; the MX450 24% of its int8 and 8% of its fp16 (hot and clock-limited), 89% of its bandwidth; the Iris Xe 22% of its
int8 and 19% of its fp16 catalogue figures (OpenVINO `DEVICE_GOPS`) and 34% of the RAM bandwidth.

## Declared capability (after the fixes)

| Device | int8 TOPS | fp16 TOPS | Bandwidth GB/s | AI memory MB | Source |
|---|---|---|---|---|---|
| `cpu.0` | 2.99 | 0.75 | 51.2 | 16123 | estimate from cores × base clock × instructions; bandwidth from the RAM |
| `gpu.0` | 11.29 | 5.64 | 56.0 | 2048 | driver: SM count × clock × the per-SM rate of compute capability 7.5 without tensor cores (45.16 and 22.58 before the fix) |
| `gpu.1` | 8.6 | 4.3 | 51.2 | 8061 | OpenVINO `DEVICE_GOPS`; bandwidth from the RAM; memory: half the RAM |

## Problems found

Fixed (see CHANGELOG.md, "Não lançado"):

- The MX450 was declared at the Turing tensor-core rate (45.16 int8, 22.58 fp16 TOPS), four times the rate of its cores (11.29 and
  5.64), as a TU117 has no tensor cores: a compute capability 7.5 card with fewer than 30 SMs now counts its core rate.
- `cpu.0` had `shared_memory: true` with OpenVINO installed (OpenVINO calls its CPU `INTEGRATED`) and `false` without it; the CPU now
  keeps `false` whatever runtime is installed (the same fix reached `main` on its own; the merge keeps that one, with its
  `explain` text).
- `describe device` and `logs run` dropped every name after the first without a word; a second name is now an error with a hint.
- `set backend-python` with an unquoted path that has a space said `missing backend or python`; it now says it got too many words and
  asks for quotes.
- `completion` without a shell said `unsupported shell: `; it now says `missing shell`.
- The CUDA bandwidth check showed the 512 KB L2 as `0 MB`.
- With no runtime installed, `run benchmark ai gpu.1` told the Iris Xe to install CUDA among others. Fixed on `main` (the hint names
  only the runtimes that can measure the chip): it now says to install wgpu for Vulkan.
- Tab completion offered every option of `run benchmark` after `run benchmark disk -`; each benchmark now offers its own.
- The README now says that Windows PowerShell 5.1 does not complete the options after a `-`.
- The `explain devices` text of `max_pcie_lane_count` (see below) now says what the field holds.

Checked, not a problem: `max_pcie_lane_count` is 16 and the link runs x4 under load. The 16 is what the MX450 supports, the same
"Max 16x" that `nvidia-smi` shows; the laptop wires the slot x4, and Windows does not report the width of the root port
(`8086:9a09`), so the inventory cannot know it. `get usage` shows it: `pcie_lane_count` 4 under load, as its description says (low
under load: a slower slot). The `explain` text of `max_pcie_lane_count` now says that the board may wire fewer lanes.

Open:

- The CPU estimates count two 512-bit units per core, as in server parts: 256 int8 operations per cycle for AVX-512 VNNI and 64
  fp32 operations for AVX-512F (4 cores × 2.918 GHz × 64 = 0.75 TOPS fp16, which runs as fp32). The client Tiger Lake has one
  512-bit FMA unit, so both estimates are likely twice too high here (measured 0.66 and 1.03 of 2.99 TOPS int8, 0.22 and 0.29 of
  0.75 fp16, in the two runs); the instruction sets do not tell how many units a core has.
- OpenVINO lists the MX450 through OpenCL and `run benchmark ai` measures it there too, though CUDA measures its matmuls 325 to 500
  times faster (one fp16 matmul took 151.8 s, about 153 s in the second run); `--backend cuda,directml` avoids it. The
  `can_measure` that `main` gave OpenVINO (Intel GPUs only) is used for the hints, not for choosing what to measure. Whether a
  runtime should measure a chip of a vendor it does not support is left to the project owner.
- In `get devices`, the Iris Xe has no `hint` when only Vulkan is present, because Vulkan counts as a backend; `run benchmark ai`
  says to install wgpu (the same as the Arc on the Core Ultra 7 155H machine).
- The Iris Xe row keeps OpenVINO's bandwidth (16.8 GB/s) while Vulkan measures 39.5 GB/s on the same chip: the chip keeps the
  runtime that measured its compute, with that runtime's bandwidth (ADR-0024). Its score and LLM ceilings follow the lower figure.
