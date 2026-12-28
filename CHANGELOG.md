# Changelog

All notable changes to hw-ai-probe are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and the versions follow [Semantic Versioning](https://semver.org/). The why of the architectural decisions is in the
[ADRs](docs/adr/README.md).

## [Unreleased]

## [0.8.0] - 2026-12-29

This version brings the smoke test inside the package: after `pip install`, one command tells whether the library works on your machine.
The output contract goes to version 6, which adds the output of `run smoke-test` and changes none of the existing ones.

### Added
- **`run smoke-test`, to check that the library works on your machine (ADR-0045):** the smoke test was a file to download from the
  repository. It now comes with the package and serves any machine, with a CPU only too: what the machine does not have is `SKIP`, with
  the reason. A failure makes the exit code 1. It takes about a minute, uses no network and removes what it made. `--heavy` also runs every
  benchmark on every chip.

### Changed
- **`smoke.py` no longer asks PyPI whether the files are the published ones:** `--published`, `--offline` and the `published` line of the
  summary are gone, and in the file of `--file` the fields have the names of `run smoke-test -o json`. The `fingerprint` stays.

## [0.7.0] - 2026-12-28

This version says who uses each chip: the programs on every GPU and NPU of a Windows machine, and on the NVIDIA cards of a Linux one. It
also stops mixing up two identical cards, in the live readings and in the benchmarks. Identical cards were tested only with simulated
data, and DirectML was not run on a real card for this version. The output contract goes to version 5, which adds three fields to the
processes of `gpu_usage.read_now()`, one to the cards of `gpu_usage.read_devices()` and the output of `get device-processes`, and changes
none of the existing ones.

### Added
- **The card of each process that uses an NVIDIA GPU (ADR-0040):** with two cards, the processes of `gpu_usage.read_now()` came without
  saying where each one was. `gpu_usage.read_now(inventory)` now gives each its `device` (`gpu.0`), and `backend` and `index` come even
  without the inventory. A process in two cards has a row for each.
- **`get device-processes`, the programs that use each GPU and NPU (ADR-0041):** `get usage` said that a chip was busy, not who kept it busy.
  On Windows it covers every GPU and NPU of any vendor, without administrator: the usage, the dedicated memory and the shared memory of
  each program in each chip. 0 was measured and `null` is unknown. On a card under a load that the Windows counters do not see, as may happen with
  CUDA, the usage of its programs is `null`. On Linux it covers the NVIDIA cards, with the memory only. `get device-processes npu.0` shows one
  chip; in Python, `device_processes.read()`.
- **The PCI address of each NVIDIA card in Python:** `gpu_usage.read_devices()` gives it in `pci_slot`, written like the one in `raw` of
  `get devices`.

### Changed
- **Two identical NVIDIA cards on Windows no longer swap readings in `get usage` (ADR-0042):** the temperature, the clock and the usage
  of one could show up in the other, and `gpu.0` could be a different card than in `get devices`. Each card is now found by its PCI
  address, and the ids follow the same order in both commands. When Windows does not say the address, the temperature and the clock of
  identical cards come out `null` and the usage is only what the Windows counters see, instead of possibly the other card's.
- **Two identical cards no longer swap their indexes in `get devices` (ADR-0043, ADR-0044):** the benchmark of one card could run on the
  other. With every runtime (CUDA, DirectML, OpenVINO, Vulkan and ROCm), the index now goes by PCI address. When the address is unknown,
  `index` (`device` in OpenVINO) is missing in `backends`, `dxgi_index` in `raw`, and the benchmarks say that they cannot tell the card
  instead of measuring one of them. Machines without two identical cards see no change.

## [0.6.0] - 2026-12-26

This version measures more safely and on more machines. A Python program can run any benchmark in a process of its own, with a time limit,
and a watched run can keep the peak of its memory. A 64-bit ARM Linux and an Android are now read right, a card is no longer measured
through a runtime made for other chips, and ONNX Runtime no longer sends usage data when the library uses it. The output contract goes to version 4,
which adds two fields to the runs and changes none of the existing ones.

### Added
- **The memory peak of each watched run (contract version 4):** with `memory=run_memory.watcher(inventory)`, `sentinel.Run` and
  `sentinel.watch_process` record the most RAM the program and its children used (`process_memory_mb`) and how much more memory of the
  chip in `device` was in use than before the run (`device_memory_mb`). Both are in the events (`logs run`) and in `get runs` and
  `get health`, also for a run that failed. Without `memory`, nothing changes. Another program that takes memory of the same chip
  meanwhile counts in `device_memory_mb`; on macOS there is no `process_memory_mb` (ADR-0034).
- **`benchmark_process.run(benchmark, devices, options, timeout_s=…)` in Python:** runs any `run benchmark` in a process of its own and gives
  the dict of its `-o json`. Past the time limit (30 minutes, if you give none) it ends that process and its children, so a chip that
  hangs no longer holds your program. A wrong option, a failure and the time limit raise `Error` with a hint; the warnings, such as a machine on
  battery, go to `warn`; with `log`, the run is in the sentinel log like any other (ADR-0037).

### Changed
- **`run benchmark ai` measures the memory bandwidth of an ARM64 CPU through OpenVINO:** it came out `null`, with no score and
  `checked: false`, because OpenVINO has no fp16 matrix × vector there. It is now measured in fp32 (`runs_as: fp32`), and the chip
  gets its score and its tokens/s.
- **OpenVINO measures an NVIDIA or AMD card only when you ask, with `--backend openvino` (ADR-0035):** it is made for Intel GPUs, and on
  an MX450 its matrix multiplications were 325 to 500 times slower than with CUDA. Without the option, `run benchmark ai` measures the
  card with CUDA, DirectML and Vulkan; if none of them is there, the `hint` says what to install and that OpenVINO can be asked for.
  With the option, the `hint` says that the numbers do not represent the card; `concurrency` and `image`, which refused it, follow the
  same rule. The card still lists `openvino` in `backends`.
- **`run benchmark ai` measures int4 on server CPUs where that test came out not checked:** on a Xeon with AVX-512 FP16, OpenVINO
  unpacks the int4 weights to compute in fp16. The test is now repeated in fp32, where they stay in int4, and the
  `int4 LLM decode` row has its bandwidth and `checked: true` (ADR-0036).
- **The declared TOPS of the CPU no longer changes from one reading to the next in a Linux virtual machine:** where the name of the CPU has no
  clock (AMD EPYC, for example), `base_clock_mhz` was the clock of the moment, often the turbo, and the declared TOPS followed it. It
  is now the nominal clock, so both values may be lower than before: 2445 MHz on an EPYC 7763 that showed 2617 to 3370.
- **`run benchmark vram` checks the free commit before it fills the card (ADR-0038):** on Windows what is kept on the card also counts in
  the memory the system can promise to programs, so with little of it left the benchmark could make other programs fail. The card is
  now left out, with how much is needed and how much is free in `problem`. Nothing changes where the system has no such
  limit (macOS, and Linux unless `vm.overcommit_memory` is 2). In Python, `usage.commit_available_mb()` reads that number alone.
- **`sentinel.watch_process` ends the command when the program that watches it stops with an exception** (Ctrl+C, an `echo` that fails). It used to
  leave the command running and the run without an end in the log. A command that does not start is now an `error` in the log too.

### Fixed
- Inventory:
  - **On 64-bit ARM Linux the processor was listed twice** when OpenVINO is installed: `cpu.0` without a name and `cpu.1` with the name
    OpenVINO gives. It is now one device, with the name `lscpu` knows (`Neoverse-N2`, `Cortex-A55 + Cortex-A76`) or, without it,
    the numbers of its cores (`ARM 0x41:0xd49`). `get usage` shows the same name.
  - **On Android (Termux) the processor came out as `unknown CPU`** with Python 3.13 or newer: Android is now read as Linux, which also
    gives the memory, the instructions and the disks that the system lets a program see.
- AI runtimes:
  - **OpenVINO or ONNX Runtime sometimes failed to load on Linux:** with both in the same Python as the library, they were loaded at
    the same time, and now and then NumPy broke ("cannot load module more than once per process") and the backends went missing from
    the inventory. They are now loaded one at a time.
  - **ONNX Runtime tried to send usage data to Microsoft when the library probed it** (seen with 1.32 on Linux), and kept a device id
    in the user's cache folder. The library now turns this off with `ORT_DISABLE_TELEMETRY=1`, as it already did for OpenVINO. A value
    the environment already sets is kept.
- AI benchmark:
  - **A test that OpenVINO refuses says why:** `check` showed only a place in the source of OpenVINO (`Exception from src/…`).
- Custom benchmark:
  - **On Windows, a program of `run benchmark custom` that passed `--timeout-s` could go on running,** and the command stopped now and then with an
    `ArgumentError`: the reading of its memory and the end of the program got in each other's way. The program and its children are now ended.
  - **A program that could not be ended left a temporary folder behind on Windows:** a later benchmark now removes it, a day after the
    program that made it ended (ADR-0039).
- Python API:
  - **`ai.declared(inventory)` left out the TOPS that OpenVINO declares** (integrated GPU and NPU) when it was called without `ctx`,
    with no error, and **`ai.measure(inventory)` stopped with an `AttributeError`**. `ctx` is now really optional in both: without it,
    they use this machine.
  - **`sentinel.watch_process` could wait forever past `timeout_s`**: when the system could not end the command (one stuck inside a driver), and when
    the command had ended and a child of it still held its output. It now gives up in both cases, and the log says if the process is still running.

## [0.5.0] - 2026-12-23

This version answers more about each chip than its AI speed: how many jobs fit together, how much memory a card really gives, how
fast it does image and video work, and whether a program of yours runs on it and answers right. It also tells how much memory the
system can still give to programs, and which ones hold it. The output contract goes to version 3, which adds outputs and fields and
changes none of the existing ones.

### Added
- **`run benchmark concurrency [device...]`:** how many jobs a chip takes at the same time. It runs 1, 2, 3… copies of one synthetic
  job (`--copies`, 4 by default), each in its own process, and gives the throughput they add up to, how evenly the chip is divided,
  the longest wait and the memory of each copy. `--memory-mb N` makes each copy keep that much memory in use, to answer whether two
  heavy jobs fit together (ADR-0026).
- **`run benchmark vram [device...]`:** the memory a card really gives before the system moves part of it to the RAM (the Windows driver
  does it without an error, many times slower) or the card refuses more (ADR-0027). It needs PyTorch with CUDA.
- **`run benchmark image [device...]`:** 1080p frames per second of image effects without AI (blur, sharpen, glow, vignette), counting
  the way of the frame to the chip and back (ADR-0028).
- **`run benchmark video --folder <folder> [device...]`:** 1080p frames per second that each chip compresses and reads in H.264, HEVC and AV1, with the
  ffmpeg installed on the machine (ADR-0029). The test clip (about 200 MB) is kept in `--folder` only during the measure. The
  arguments for AMD GPUs are there, but were not tried on a card yet.
- **`run benchmark custom [device] --expected <file> [--input <file>] -- <program> [arguments]`:** runs your own program once, for example one
  that runs a real AI model, and says whether it worked, whether its answer matched, how long it took, the RAM and the chip memory it
  used and the usage of every device meanwhile. The answer is compared as `text`, `words` or `exact`, with a minimum similarity
  (`--min-similarity-pct`), or by a program of yours (`--checker`) when it is an image or a voice. The program learns the chosen chip
  by the name each runtime gives it (`{cuda}`, `{openvino}`, or the `HW_AI_PROBE_DEVICE…` variables), and may report the time of
  the work without the loading (`HW_AI_PROBE_WORK_TIME_FILE`, `reported_work_s`). In Python: `custom.measure`
  (ADR-0030).
- **`usage.sample(inventory)`:** the reading of `usage.read()` with an inventory already collected, without waking up a card that is asleep.
- **`screen_state` in every benchmark:** whether the screen was `on` or `off` while it measured, `changed` between the start and the end, or `none`
  (no screen connected). `null` when the system does not say, and always on macOS. With the screen off, the command warns on stderr:
  a Windows laptop in modern standby may measure lower (ADR-0031).
- **`commit_available_mb` and `commit_limit_mb` in the memory row of `get usage`:** how much memory the system can still promise to programs,
  and the most it can. On Windows a new program fails when it ends, even with gigabytes of RAM free. `null` where the system has no
  such limit: macOS, and Linux unless `vm.overcommit_memory` is 2. In Python, `usage.system_memory()` and
  `usage.free_for_programs_mb()` (the smaller of the free RAM and the free commit) (ADR-0033).
- **`get processes [pid...]`:** the programs that hold the most memory now (10, or `--limit N`), with the commit, the RAM and the peak of each.
  On Windows it reads all of them without administrator. On Linux the commit is `null` and the order is by RAM. Not on macOS. In
  Python: `processes.read()`.
- **Contract version 3:** the outputs of the five benchmarks and of `get processes`, `usage.system_memory()`, `screen_state`, the two commit
  fields and the unit `_fps`. No existing field changed.

### Changed
- **The OpenVINO int4 test no longer counts weights the runtime unpacked in RAM (ADR-0025):** on a CPU where the compiled model
  showed the weights in int4 but took about 8× their size in RAM (a Xeon with AMX), the test came out `checked` with a bandwidth
  counted at half a byte per weight, below what is really read. When the compiled model takes more than twice the int4 weights in
  RAM, the test now comes out not counted, with a note giving both sizes. GPUs and NPUs are unchanged.
- **The memory, AI (except with CUDA) and concurrency benchmarks respect the free commit:** they chose their size by the free RAM alone, so on a Windows with
  little commit left they could fail, or make another program fail. They now measure less, or say how much is missing.
- **The usage of an NVIDIA GPU on Windows now includes CUDA work:** `get usage` could show a card near 0% while a CUDA program kept it
  at 98%, because the Windows counters may not have an engine for CUDA. `utilization_pct` is now the higher of the counters and
  `nvidia-smi`.

## [0.4.0] - 2026-12-15

This version measures more chips: GPUs through DirectML and through Vulkan, old NVIDIA cards and CPUs in virtual machines. The
output contract goes to version 2 (measurement conditions, LLM token ceilings per chip). Several commands that used to answer
"nothing" with exit code 0 now fail with exit code 2: see Changed.

### Added
- **`run benchmark ai` measures GPUs through DirectML:** the `directml` backend, which only appeared in the inventory, now
  measures each GPU (DXGI adapter) with ONNX Runtime + DirectML, in the Python that has it
  (`pip install onnxruntime-directml numpy onnx`). It reaches GPUs that current PyTorch and OpenVINO no longer support, such as
  the HD Graphics 4400 and the GeForce GT 740M. Each test runs on the GPU only: what it cannot run fails, instead of falling back
  to the CPU. A GPU without fp16 measures fp16 in fp32 (`fp16_runs_as: fp32`), an int8 that does not match NumPy does not count,
  and `int8_runs_as` is `null` (ADR-0015).
- **`run benchmark ai` measures the GPU memory bandwidth through Vulkan (ADR-0024):** the `vulkan` backend, which only appeared
  in the inventory, now measures the bandwidth of each GPU in the Python that has `wgpu` (`pip install wgpu numpy`), on GPUs of
  any vendor, on Windows and Linux, and gives the LLM tokens/s ceilings. It does not measure TOPS: with it alone, int8 and fp16
  are `null`, the chip has no score, and `checked` covers what it measured. A chip that also has a runtime that measures compute
  keeps that one.
- **`run benchmark ai --backend <runtime[,runtime]>`:** measures only with the runtimes asked for
  (`run benchmark ai gpu.0 --backend cuda`). A chip with none of them is left out of the result; a wrong name is an error that
  lists the runtimes that measure.
- **Measurement conditions (contract version 2, ADR-0018):** `run benchmark ai` reports the power profile (`power_profile`, with
  `power_profile_source`) and, per chip, the highest temperature while it was measured (`peak_temperature_c`,
  `peak_cpu_temperature_c`). The sentinel accepts `sensors` (for example `usage.temperatures`): the temperatures go into the
  events, and `get runs`/`get health` show the peak per device (`peak_temperatures`). `usage.temperatures()` reads only the
  sensors and does not wake a suspended card. On Windows, the Windows 11 power mode is not read yet, and the CPU temperature is
  the hottest ACPI thermal zone.
- **Tab completion past the resource:** Tab completes the fixed names of a command (`ai`, `disk`, `memory`), the options of
  that command or benchmark after a `-`, the formats after `-o`, the resources of `explain` and the shells of `completion`, in
  bash and PowerShell. After an option that takes a path (`--file`, `--folder`, `--log`), bash completes files.
- **GPU clock without a usage plugin (Linux):** when no plugin reports the clock, `get usage` reads it from the sysfs of the PCI
  device (an integrated GPU such as the HD Graphics 520 used to show only `-`). A suspended GPU is not read, so as not to wake
  it.
- **`set backend-python cuda <python>`:** the PyTorch that measures through CUDA can live in another Python environment too.

### Changed
- **LLM tokens/s in a band of three sizes per chip (contract version 2, ADR-0021):** the sizes were the same five on every chip
  (3B to 70B), and a 2 GB card came out all `null`. The ladder goes from 0.5B to 671B (0.5, 1, 1.5, 3, 7, 14, 32, 70, 120, 235,
  405 and 671), and each chip carries the three largest that fit its memory (or the three smallest, `null` when they do not
  fit). Fields outside the band are absent, and `0.5` is written `0_5` (`llm_0_5b_int4_tok_s`). The table of `run benchmark ai`
  has one column per size that some chip has, instead of the fixed 7B column.
- **Commands that answered with exit code 0 now fail with exit code 2:**
  - `get runs <name>` for a run that is not in the log (`unknown run`, as `logs run` already said). To wait for a run to start,
    use `logs run <name> --follow`.
  - `get usage <device>` for a device that does not exist (`unknown device`). A device that exists but got no reading has no
    row and a warning on stderr.
  - `get runs`, `get health` and `logs run` with a `--log` that does not exist (`log not found`; they used to answer
    `healthy: True` with zero runs). `logs run --follow` can still wait for the log to appear.
  - `describe device` and `logs run` with more than one name (the second one was dropped silently).
  - `run benchmark memory` and `disk` with a device (it was dropped silently): only the AI benchmark measures chips.
  - `run benchmark` with an option of another benchmark (`--seconds` on `memory`, `--size-mb` or `--folder` on `ai`).
  - `run benchmark ai <chip> --backend <runtime>` when that runtime does not measure the chip.
  - a command after `--` (`get devices -- ls` listed the devices and dropped the `ls`).
- **`set backend-python` checks what it gets:** it refuses a backend that does not exist and a Python that lacks the backend's
  module (`openvino`, `torch`, `onnxruntime`), saying what to install.
- **TOPS with two decimals everywhere:** the declared TOPS (CUDA driver, OpenVINO catalogue) and the TOPS measured through CUDA
  were rounded to one decimal, and a small chip came out as 0.7 or 0.0. Below 0.1, a measured value keeps two significant
  digits (0.0034 instead of 0.0).
- **The table of `run benchmark ai` shows `problem` and `hint`:** the reason a chip was not measured was only in `-o json`.
- **`run benchmark disk --folder` creates the missing folder** (and the folders above it) and keeps it, as `--file` already did;
  it used to stop with `folder not found`. A path that cannot become a folder gives `could not create the folder`; a file given
  as a folder gives `not a folder`.
- **Dates in the measurements file carry seconds:** `measured_at` and `updated_at` are written as `YYYY-mm-ddTHH:MM:SSZ`, like
  the run log (they had minutes only). Files already written stay valid.
- **Files written by `--file` end lines with LF on Windows too** (they used CRLF), like the measurements file.
- **The agent skill (`get skill`) stands on its own:** it no longer points to the README, and it leaves the meaning of each
  field to `explain`. It now says how to install and check, what to ask the user before doing (installing anything, writing the
  configuration, running the AI benchmark) and how a program writes the run log through the Python API.
- **README without its second part:** the reference for AI agents is gone from it, because the skill and `explain` answer it
  for the installed version. What goes deeper (what each backend needs, how each number is declared and measured, where the
  data comes from) is in `docs/reference.md`.
- **Windows and Linux with the same support (ADR-0019, supersedes ADR-0011):** neither is the main system any more.

### Fixed

**AI benchmark (`run benchmark ai`, `get capability`)**
- **Hints name only what can measure the chip:**
  - a chip with no runtime was told to install "cuda or directml or openvino"; the hint now names only the runtimes that can
    measure it (an Intel GPU: DirectML or OpenVINO; an NVIDIA card: CUDA or DirectML; an x86 CPU: OpenVINO);
  - with `--backend`, the hint names only the runtimes asked for;
  - a GPU that only has Vulkan (bandwidth, no score) gets a hint, in `get devices` too, naming what would give it TOPS and a
    score;
  - an NVIDIA card below compute capability 5.0 was told to install a PyTorch that does not run on it; the hint says no PyTorch
    build measures it through CUDA and points to its other runtimes;
  - a chip that the installed runtime does not list is told so, instead of being told to install it;
  - a card that lists a runtime but has no Python that measures gets that runtime's hint (install PyTorch with CUDA, then
    `set backend-python cuda <python>`).
- **DirectML measured the wrong GPU on a laptop with two GPUs:** the adapter order in DXGI changes from one process to another,
  and each GPU came out with the numbers of the other. The adapter is now found by its LUID.
- **A slow chip no longer hangs the measurement (ADR-0020):** a card that takes 40 s per inference ran for over an hour and was
  killed with no answer. The script has a deadline: what does not fit is left out with a note, and the answer carries what was
  measured.
- **The OpenVINO measurement no longer runs out of memory (ADR-0014):** on a CPU with a large cache (504 MB of L3) it passed
  13 GB of RAM and the system killed it. Only the sizes that fit the free RAM are measured; when none fits, the chip carries
  `problem` and `hint` saying how much is missing.
- **A chip without native int8 failed for no reason (ADR-0017):** it came out `checked: false` with `problem: null`, and so did
  the whole machine. The precision the chip does not run natively is left out, `check` says which, and the row stays checked;
  an int8 that ran and was wrong still fails.
- **`fp16_runs_as` on NVIDIA cards without native fp16:** a card below compute capability 5.3 (Kepler and Maxwell) said `fp16`
  although the measured number is the fp32 one. It now says `fp32`, as DirectML and OpenVINO do.
- **`runs_as` of single tests:** an int8 refused by cuBLAS stayed `int8` with no result (now `null`); the bandwidth rows of the
  NPU said `f16` (now `fp16`); an emulated int8 was listed twice in the `check` of OpenVINO (now one note per test).
- **Declared TOPS of older NVIDIA cards:**
  - Kepler (3.x) and Maxwell (5.0, 5.2) cards had none: fp16 counts the fp32 rate and int8 is `null`;
  - Turing cards without Tensor Cores (GTX 16xx, MX450, MX550, T400 to T2000) were declared at four times their rate; they now
    count the rate of their cores, and `declared_source` says `without tensor cores`;
  - a laptop card that powers down a few seconds after being queried lost its declared numbers in `get capability`;
  - a card whose old driver has no `compute_cap` in `nvidia-smi` came out without `instructions` and `precisions`.
- **`declared_source` covers every declared number:** when the bandwidth comes from the system RAM (an integrated GPU, an NPU,
  the CPU), the source says so; it used to be `null` or to mention only the TOPS.
- **L2 cache below 1 MB in the `check` of CUDA:** it read "twice the 0 MB L2"; it now shows the fraction (`0.5 MB`).

**AI runtimes**
- **OpenVINO tried to send telemetry when the library probed or measured it (ADR-0023):** every runtime Python the library runs
  now has `OPENVINO_TELEMETRY_OPTOUT=1`, and the DirectML script calls `disable_telemetry_events()` of ONNX Runtime; a value the
  environment already sets is kept.
- **`nvidia-smi` of old drivers (Windows):** drivers older than the DCH ones install it outside `PATH`, and the card came out
  without the `cuda` backend, without declared bandwidth, without temperature in `get usage` and with the hint to install the
  driver it already had.

**Memory and disk benchmarks**
- **`memory`: the block follows the CPU cache (ADR-0016):** a block close to the cache measured the cache, not the RAM, with no
  warning. Below 8× the largest cache the result carries a note, and the default block grows up to that limit (at most
  1024 MB, within the free memory). With almost no free RAM the measurement does not start (it used to report 0 GB/s, checked).
- **`memory`: a `--size-mb` larger than the free memory is refused** before allocating, and the error says how much fits (on
  Linux it used to send the machine into swap).
- **`disk`: the write speed was underestimated:** the sha256 was computed inside the timed write (188 MB/s instead of
  ~395 MB/s on a slow CPU).
- **`disk`: a folder in memory (tmpfs, ramfs)** carries a note saying it measured the RAM, not a disk. A mount over another one
  on the same point and the octal escapes of `/proc/mounts` are read correctly.
- **`disk`: a folder without permission** gave the raw `PermissionError` and exit code 1; it is now the usual folder error
  (exit code 2).
- **`--file`:** `memory` and `disk` accepted it and wrote nothing; the path is tested before the work, so a benchmark no longer
  runs for minutes to fail when writing; an empty `--file=` is no longer ignored; a failure to write names the file.
- **`--size-mb` and `--seconds` with a wrong value:** `--size-mb -5` said `invalid --size-mb: True`. A negative number is read
  as the value, and the message shows what was typed or says the value is missing.
- **Help of `run benchmark`:** it lists the options of each benchmark (`--size-mb` was shown for `disk` only).

**Inventory**
- **Windows without WMI/CIM (a sandbox) and the NPU through DXCore:** when every CIM query comes back empty, the warning is
  `cim` instead of only `cim.disks`, and the GPUs keep the memory read from the registry and their PCIe link. DXCore reads the
  PCI model and the dedicated and shared memory (`shared_memory: true` on the NPU), and the plugins recognise the vendor by the
  PCI model or the name when `vendor` is missing.
- **Integrated GPU on Linux without a runtime (ADR-0022):** it came out as a dedicated GPU, without the RAM bandwidth in
  `get capability`. A GPU right on the PCI root bus, with no memory of its own, is now `shared_memory`, as on Windows (not in a
  virtual machine, where dedicated cards sit on the virtual bus).
- **`shared_memory` of the CPU changed when OpenVINO was installed:** a runtime no longer changes it, and `explain devices` says
  the field belongs to GPUs and NPUs.
- **Server CPU in a virtual machine (Linux):** without `cpufreq`, `base_clock_mhz` was `null`, and with it the declared TOPS of
  the CPU. It now comes from `cpufreq`, else from the `@ N GHz` of the name, else (inside a hypervisor only) from
  `/proc/cpuinfo`.
- **Declared RAM bandwidth on Linux without root:** the memory modules came only from `dmidecode`, which needs root. They now
  come from the DMI table that udev already makes readable to everyone.
- **`precisions` lists `fp16`** on a CPU with `avx512_fp16`.
- **NEON on a 32-bit ARM Linux (not officially supported):** the kernel writes `neon` there (`asimd` on 64 bits), and it was
  left out of the CPU `instructions`, and `int8` out of its `precisions`.
- **PCIe of a chip without a link (Linux):** an integrated GPU came out with `max_pcie_lane_count: 255`; a width that is not
  real is `null`.
- **Description of `max_pcie_lane_count`:** it is the most the chip supports, not the width of the link; `explain` says so and
  points to `pcie_lane_count` in `get usage`.

**Runs and usage**
- **Run time with `sensors`:** reading the temperatures takes seconds on Windows, and that time went into `elapsed_s` (a 0.9 s
  run came out as 5.7 s).
- **`problem` of a command that exited with an error:** it showed only the last output, or nothing. The message starts with
  `exit code N`, followed by the end of the output.
- **`logs run --follow` of a lost run:** it waited forever. It now prints what there is and ends with an error (`run lost`,
  exit code 2). A run is `lost` only when neither the watcher nor the child is alive, and `--follow` reads only the events of
  the run it follows and prints its JSON in ASCII, like the rest of the console.
- **Memory and runs on macOS (not officially supported):** the memory row of `get usage` came out empty, and a run was
  recorded without `pid_started_at`, so `get health` could take another process with the same pid for the run's. The memory
  comes from `sysctl` and `vm_stat` (what is available is the free, inactive and speculative pages), and the process data from
  `ps`, to the second.

**Console**
- **`--output=<format>`** is accepted like `--output <format>`, as `--option=value` already was for the other options.
- **Paths with `~` and relative paths:** `--folder '~/x'` gave `folder not found`, and the two `set` commands wrote a relative
  path that only worked from that folder. `--folder`, `--file`, `--log` and the two `set` commands accept `~` and use and write
  the absolute path.
- **An unknown option on a command with no options of its own** said "accepts: none"; the hint lists the options of the command
  and reminds `-o` and `--no-headers`.
- **Values with several lines no longer break the tables:** the lines are joined with ` | `; `-o json` keeps the text as it is.
- **`explain`:** `explain benchmark` described `device`, `checked` and `check` with the text of the AI benchmark; `explain
  devices` did not describe the rest of `scan devices` (`schema`, `os`, `memory`, `disks`, `audio`, `warnings`);
  `explain runs` mixed the fields of `logs run` with those of `get runs` and did not say when a run is `stalled` or `lost`;
  `explain usage` said `memory_mb` was the one of `get devices` (it is what the system lets programs use now, and can be
  smaller); `explain backend-python` and `explain python-search` showed no field.
- **`set backend-python` with extra words:** a path with a space and no quotes said `missing backend or python`; extra words
  have their own error, and the hint asks for quotes.
- **`completion` without the shell** said `unsupported shell: `; it now says `missing shell`.

**Package**
- **Third-party notices:** `udevadm`, the Windows power and process components and the build and CI tools were missing.

## [0.3.1] - 2026-12-13

### Added
- **Claude Code plugin:** the repository is a marketplace (`.claude-plugin/marketplace.json`); `/plugin marketplace add
  assisjrs/hw-ai-probe` and `/plugin install hw-ai-probe@hw-ai-probe` install the skill. It now lives in
  `plugins/hw-ai-probe/skills/hw-ai-probe/SKILL.md`, where `gh skill install` and `npx skills add` find it too.
- **README on the PyPI page:** PyPI and CI badges and the installation as a Claude Code plugin (the package does not change).

## [0.3.0] - 2026-12-13

### Added
- **`get skill [--file <path>]`:** the skill for agents ships in the package; the command shows the text (in `-o json`: `name`,
  `description`, `content`) or writes it where you say, with no network. In the repository, the skill is in
  `skills/hw-ai-probe/SKILL.md`, the Agent Skills layout, so that `gh skill install` and `npx skills add` copy only it.
- **`Console.command(..., text=)`:** a command that returns a document declares the text field, which the table prints as it is.

### Changed
- **Python API in English:** all the code moves to English: packages, modules, functions, classes, constants, parameters,
  comments and docstrings. The main ones: `hw_ai_probe.inventory` (`collect()` in place of `levantar()`), `commands`,
  `contract` (`validate()`), `power`, `ai` (`measure()`), `measurements` (`now()`, `from_local()`, `load()`, `write()`,
  `register()`), `processes` (`parents_of()`), `sentinel` (`Run`, `watch_process()`, `events()`, `health()`), `usage`,
  `gpu_usage` (`read_now()`, `read_devices()`), `console` (`Console.command()`, `Console.run()`, `Error`). The `inventario=`
  parameter of `usage.read` becomes `inventory=`. The contract file becomes `contract.json`, and the `python: uso_gpu.*` outputs
  of the contract become `python: gpu_usage.read_now()` and `read_devices()`.

### Fixed
- **Redirected output on Windows:** with the output going to a file or to another program, Python wrote in cp1252: the JSON came
  out with bytes that are not UTF-8, and `explain` stopped at the `→` character. The JSON comes out in ASCII (accents as
  `é`) and the redirected text in UTF-8.
- **CPU without NumPy:** FMA, F16C and BMI2 come from `cpuid` (leaves 1 and 7); without NumPy they were missing, and the declared
  fp16 of the CPU fell by half (ADR-0009).
- **`timeout` error class by mistake:** an output with "passed" followed by a number ("checks passed 10/12") was classified as
  `timeout`.
- **Incomplete `explain`:** `explain runs` did not explain `pid`, `pid_started_at` and `heartbeat_max_s` of the events;
  `explain health`, the fields of the runs inside `problems`; `explain benchmark`, the fields of `result` (memory and disk), of
  the reference and of the machine (`best_score`, `total_score` and the TOPS totals).
- **Third-party notices:** the `metal` backend was missing (the `system_profiler` of macOS).

## 0.2.0 - 2026-12-13

This version deepens the AI capability: new test shapes, steadier measurements, the expected tokens per second of an LLM and a
more faithful picture of the CPU. The score formula changed: the scores of chips with more than 8 GB do not compare with those
of 0.1.0.

### Added
- **Transformer attention in the AI benchmark:** it measures attention (32 heads, 512 tokens) in fp16, the central piece of LLMs.
- **LLM generation with int4 weights:** it measures how many GB/s of compressed weights each chip reads, outside the score; it
  only counts when the compiled model shows the weights in int4 (ADR-0010).
- **fp16 with fp16 accumulation through CUDA:** the fp16 matmul is also measured accumulating in fp16, the mode the declared
  number of consumer cards assumes; it appears in the tests, outside the number of the chip, which is the one with fp32
  accumulation (ADR-0006).
- **Command line options:** `--version`, `--help` after any command, `--option=value`, and an unknown option becomes an error
  (exit code 2) with the list of the accepted ones.
- **Tab completion** for both names, `hw-ai-probe` and `hw`; `__version__` in the package.
- **Authorship:** the name in LICENSE and in `authors`/`maintainers` of `pyproject.toml` (no e-mail), as in open projects.
- **Publishing through the GitHub Release:** the package version comes from the release tag; a pre-release goes to TestPyPI
  (off until the repository is public).
- **Power source in the AI measurement:** `power_source` says whether the machine was on the outlet or on battery; on battery,
  the command warns that the numbers can come out 30–60% lower.
- **Tokens per second ceiling:** `llm_3b_int4_tok_s` to `llm_70b_int4_tok_s` per chip, from the measured bandwidth; `null` when
  the model does not fit the memory of the chip (with 1 GB to spare for the context, the activations and the runtime).
- **Summed TOPS of the machine:** `total_int8_tops`, `total_fp16_tops` and the declared ones.
- **Hybrid CPU:** performance and efficient cores in the inventory; the largest cache of the processor (`cache_mb`).
- **CPU instructions through `cpuid`:** AVX-VNNI appears on Windows; AVX-512 and AMX only count if the system enabled them,
  which the library reads through the Windows API (ADR-0009).
- **Warning in `get usage`:** when the Windows counters do not answer, the error output says why.
- **Official support in writing:** Windows x64 first, Linux next, Python 3.10 or newer (ADR-0011).

### Changed
- **Name:** the library was called elo-hardware and becomes **hw-ai-probe**: the package, the import (`hw_ai_probe`), the
  commands (`hw-ai-probe` and the `hw` alias), the configuration folder (`~/.hw-ai-probe`), the variables (`HW_AI_PROBE_*`) and
  the schemas (`hw-ai-probe/inventory/v3`, `hw-ai-probe/measurements/v2`).
- **AI score:** the memory adds one point each time it doubles above 8 GB, in place of the 32 GB ceiling (ADR-0008). All the
  scores of chips with more than 8 GB change.
- **Machine sum per memory domain:** CPU, integrated GPU and NPU share the RAM, so the sum takes the best of them, plus each
  dedicated card (ADR-0008).
- **Memory bandwidth:** measured at several sizes above twice the cache; the best one counts (ADR-0007).
- **Throughput of each test:** the median of three windows in the same total time (ADR-0006).
- **`cpuid` page:** it is born writable and becomes read-and-execute only before running (W^X), which avoids alarms from
  antivirus and corporate policies.

### Fixed
- **Power source on Linux:** it also recognises the USB_DCP, USB_CDP, USB_ACA and USB_PD_PPS sources, ignores entries of
  peripherals (`scope` equal to `Device`: mouse, dock, controller) and, on a machine with no battery of its own (a desktop),
  says `ac` instead of `battery`.
- **Process tree without `/proc`** (macOS): it returns empty instead of failing.
- **`logs run`** of a run that ended well broke the contract (the `status` field of the end event).
- **PyTorch in the same environment as the library** was not found, and the search in the environments forgot `torch` when
  OpenVINO was looked for first: CUDA was left without a measurement.
- **Inventory collected twice** in `get capability` and in `run benchmark ai <id>`.
- **Attention on the NPU:** it failed because of a sum in the check that gave infinity; the check sums one axis at a time and
  the attention now counts (ADR-0006).
- **int8 through CUDA:** the B matrix went in row order and the measurement fell into a slow path of the matrix library; with
  the right layout, a laptop RTX goes from ~22 to ~80 TOPS (ADR-0006).
- **Processor cache:** the Windows structure was read with the wrong alignment and gave 4 MB instead of 24.
- **Measurement through CUDA:** the result was lost at the end of the measurement.
- **Card bandwidth through CUDA:** the sizes no longer depend on the cache of the CPU.
- **Memory release:** the bandwidth and int4 tests release the model also when they fail halfway.
- **Low-power cores on Linux:** they now count as efficient.

## 0.1.0 - 2026-12-12

First version: inventory, live usage, checked benchmarks and AI capability, with an English console and JSON output validated
by a contract.

### Added
- **Brand-agnostic inventory:** CPU, memory, disks, GPUs and NPUs as `type.number`, with the AI runtimes that can use each
  device and what to install when none can (ADR-0004); on Windows through CIM, the registry, DXGI and DXCore, on Linux through
  `/proc` and `/sys`; warnings when a source fails.
- **Live usage (`get usage`):** memory, CPU, each GPU and NPU, temperature, clock and the current PCIe link.
- **Memory and disk benchmarks** with the standard library only, checked by sha256.
- **AI capability (`get capability`, `run benchmark ai`):** declared and measured TOPS in int8 and fp16 through all the runtimes
  of each chip, memory bandwidth, latency and the score of the chip and of the machine (ADR-0006).
- **Run sentinel:** start, heartbeats, end and error in JSONL; stalled and lost runs.
- **Runtime plugins** (CUDA, OpenVINO, DirectML, Vulkan, ROCm, Metal) in an isolated process (ADR-0002).
- **Output contract** with the same names and units in every command (ADR-0005).
- **`<verb> <resource>` console** with `api-resources`, `explain`, `completion` and output as a table or JSON.

[Unreleased]: https://github.com/assisjrs/hw-ai-probe/compare/v0.8.0...HEAD
[0.8.0]: https://github.com/assisjrs/hw-ai-probe/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/assisjrs/hw-ai-probe/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/assisjrs/hw-ai-probe/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/assisjrs/hw-ai-probe/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/assisjrs/hw-ai-probe/compare/v0.3.1...v0.4.0
[0.3.1]: https://github.com/assisjrs/hw-ai-probe/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/assisjrs/hw-ai-probe/releases/tag/v0.3.0
