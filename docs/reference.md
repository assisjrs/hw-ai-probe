# Technical reference

A deeper look for whoever wants to know where each number comes from or to diagnose an odd result. **It is not needed to use the
tool:** the tool explains itself, for the installed version, with `hw-ai-probe api-resources -o json` (the commands and their
options), `hw-ai-probe explain <resource> -o json` (the meaning of every field) and `hw-ai-probe get skill` (the protocol for AI
agents). If this text and the tool ever differ, the tool wins.

## Backends: what each one needs

A backend appears in the `backends` of a device when what it needs is installed (in this Python or in another one, pointed to by
`set python-search` / `set backend-python`); without it, the `hint` of the device says what to install. A GPU that only has
`vulkan` (which measures the bandwidth only) has a `hint` too: the runtime that would give it TOPS and a score.

| Backend | Appears with | Measures AI (`run benchmark ai`) with |
|---|---|---|
| `cuda` (NVIDIA) | the NVIDIA driver (it brings `nvidia-smi`; old Windows drivers put it outside PATH, in `Program Files\NVIDIA Corporation\NVSMI`, which is searched too); PyTorch is **not** needed for it to appear | PyTorch with CUDA (an old card needs a build that still supports it: Maxwell, `sm_50`, runs on `cu126`); below compute capability 5.3 the chip has no fp16, and fp16 runs in fp32 (`fp16_runs_as: fp32`) |
| `openvino` (CPUs, Intel GPUs and NPUs) | the `openvino` module | OpenVINO itself. It may also list an NVIDIA card, through OpenCL: it stays in `backends`, but the library measures a GPU that is not from Intel with it only when you ask (`--backend openvino`), and the `hint` says that the numbers do not represent the card (ADR-0035) |
| `directml` (GPUs on Windows) | `onnxruntime` with the `DmlExecutionProvider` | ONNX Runtime with DirectML, NumPy and ONNX (`pip install onnxruntime-directml numpy onnx`): it reaches old GPUs that current PyTorch and OpenVINO no longer support (e.g. Haswell, Kepler). Each test runs on the GPU only (the fallback to the CPU is refused); without fp16 on the chip, fp16 runs in fp32 (`fp16_runs_as: fp32`) |
| `vulkan` (GPUs of any vendor) | `vulkaninfo` (Vulkan SDK or driver) | the memory bandwidth only, with `wgpu` and NumPy (`pip install wgpu numpy`): matrix × vector in a compute shader, checked against NumPy; no TOPS, so no score, but with the tokens/s ceiling (ADR-0024) |
| `rocm` (AMD) | `rocm-smi` | — |
| `metal` (macOS) | `system_profiler` | — |

A chip with no backend that measures keeps only its declared capability (`get capability`).

## How the capability is declared and measured

- **Declared** (`get capability`): what the chip promises, dense (no sparsity). It comes from the catalogue of the runtime
  (OpenVINO `DEVICE_GOPS`), from a count through the driver (NVIDIA: SMs × clock × dense rate per SM, through the driver API) or
  from an estimate for the CPU (physical cores × base clock × operations per cycle of the best instruction set: VNNI, AVX2+FMA,
  AVX-512, AMX; efficient cores count half; on Linux the base clock comes from `cpufreq`, from the `@ N GHz` of the name or, in a
  virtual machine, from half the `bogomips`). Declared bandwidth: a discrete card (memory clock × bus) or the RAM (speed ×
  8 bytes per module) for the CPU, an integrated GPU and an NPU.
- **Measured** (`run benchmark ai`): with each runtime made for the chip that can measure (another only with `--backend`; today PyTorch with CUDA, OpenVINO, ONNX
  Runtime with DirectML and, for the bandwidth only, Vulkan through `wgpu`); the chip keeps the runtime that measured compute,
  **fully checked** and with the best score. A runtime that only measures the bandwidth (Vulkan) does not fail the chip for what
  it does not try: int8 and fp16 are `null`, `check` says it does not measure them, and `hint` says what would give the chip TOPS
  and a score (the compute runtime it lists, or the ones that can measure it), except when the measurement was asked with it
  alone (`--backend vulkan`) (ADR-0024).
  - **Compute:** the best shape that passed the check, in `int8` and `fp16`. The shapes are square matmul, LLM-prefill matmul,
    3×3 convolution and transformer attention in fp16; `throughput_tops` is the median of 3 windows and `latency_ms` the median
    of 10 single requests (3 on DirectML, which also targets slow GPUs). On CUDA, the `fp16` of the chip is the one with fp32
    accumulation (the default of the frameworks); the mode that accumulates in fp16, which the declared number of consumer cards
    assumes, appears only in `tests`.
  - **Bandwidth:** matrix × vector above twice the largest cache, only at the sizes whose measurement fits the free RAM and commit
    (otherwise the chip carries `problem` and `hint`). On an ARM64 CPU, where OpenVINO has no fp16 matrix × vector, it is measured
    in fp32 (`runs_as: fp32`).
  - **Check:** each result is checked against a reference on the CPU (fp16 and bandwidth by relative error; int8 exactly on
    CUDA, by quantization error on OpenVINO and by the maximum and the sum of each row on DirectML); what does not pass is
    `null`.
  - **Per runtime:** on DirectML each test runs on the GPU only (the fallback to the CPU is refused) and with no constant
    folding; a GPU without fp16 measures in fp32, and `int8_runs_as` is `null` (DirectML does not report it) (ADR-0015); the
    DirectML tests include neither attention nor int4. Vulkan only has the bandwidth tests, in fp32 (`runs_as: fp32`). The int4
    LLM test (outside the score) uses 4-bit weights on OpenVINO (`runs_as` = `int4` when the compiled model shows the weights in
    int4); it does not count when compiling took more than twice the int4 weights in RAM (the runtime unpacked them). It asks for
    fp16 and, only where that unpacks the weights, for fp32 (ADR-0036).
- **Tokens/s (`llm_<N>b_int4_tok_s`, only in `run benchmark ai`):** `best checked bandwidth (the higher of memory_bandwidth_gb_s
  and the checked int4 LLM decode test of that runtime) ÷ (N × 0.5 byte × 1.1)`, requiring 1 GB free in the memory of the chip.
- **Score:** the formula and the memory scale are in the
  [README](https://github.com/assisjrs/hw-ai-probe/blob/main/README.md#score-de-ia-teto-de-tokenss-e-calibração) and in
  `hw-ai-probe explain benchmark`.

## The other chip benchmarks

`run benchmark concurrency`, `vram`, `image` and `video` measure each chip (or only the ids you give), one at a time, and answer with
`devices` (one row per chip), `tests` (each step) and the conditions of the measure. As `run benchmark ai`, they are heavy: run them
with the chips idle.

| Benchmark | Question | Needs | Self-check |
|---|---|---|---|
| `concurrency` | how many jobs fit together, and how is the chip divided? | PyTorch with CUDA, or OpenVINO | every copy against the CPU before, and against itself after the load |
| `vram` | how much memory can a program really use? | PyTorch with CUDA | the sum of every block kept, at each step |
| `image` | how fast are image effects without AI, with the frame going to the chip and back? | PyTorch with CUDA, or OpenVINO | each effect against the same math on the CPU |
| `video` | how fast does the chip compress and read video? | ffmpeg in the `PATH`, and `--folder` | SSIM of the encoded clip, MD5 of every decoded frame |

- **`concurrency`:** `useful_copy_count` is the fewest copies that reach 90% of the best throughput; `max_copy_count` is the most that
  finished with every result right. `slowest_copy_tops` far from `fastest_copy_tops` means one program starves the other. To test two
  jobs of 3 GB: `--copies 2 --memory-mb 3000`. Its TOPS only compare one level with the other; the TOPS of the chip come from `ai`.
- **`vram`:** `limited_by` says what ended it: `spill` (the system moved part to the RAM), `refused`, `size`, `time` or `wrong data`.
  Where the system limits the commit (Windows, and Linux with `vm.overcommit_memory=2`), it first checks that the size of the card plus
  about 3 GB is free in `commit_available_mb`; without it, the card is not filled and `problem` says how much is missing (ADR-0038).
- **`image`:** with OpenVINO, an effect that does not compile within 60 s on a chip is left out, with the reason in `check`; the others
  are still measured, and the chip comes out not `checked`.
- **`video`:** the engine is NVENC, Quick Sync, AMF or VA-API, by the vendor of the GPU, and the software encoders on the CPU. A codec
  the chip does not have comes out `null`, with the reason in `check`. `--folder` is required: the test clip (about 200 MB) is kept
  there, in a folder of its own that is removed at the end. On Linux a GPU is measured on its own render node, so two cards of one
  vendor do not get each other's numbers. On Windows, two cards that share a video engine come out with `problem`: ffmpeg cannot be told
  which one to open.
- **`concurrency --memory-mb`:** it is the memory one copy really takes, with what its runtime keeps, as `copy_memory_mb` reads it (the
  memory of the card, or the RAM on a chip that shares it). Where nothing reads the memory of the chip, the size of the matrices counts.

## The benchmark of your own program

`run benchmark custom` runs one program of yours, once, and never looks at what it does (ADR-0030).

- **What the arguments may have:** `{input}`, `{answer}`, `{device}` (`gpu.1`) and the name of any backend of the chip (`{cuda}` → `0`,
  `{openvino}` → `GPU.1`). Any other text in braces stays as it is. The environment has `HW_AI_PROBE_DEVICE` and one
  `HW_AI_PROBE_DEVICE_<BACKEND>` per backend of the chip.
- **Similarity:** `100 × (1 − edit distance ÷ the longer of the two)`, in characters (`text`) or in words (`words`), rounded down to two
  decimals. `words` splits at spaces and punctuation, so for a language written without spaces use `text`.
  Two texts of more than about 100 thousand characters each are not compared (`check` says so).
- **`process_memory_mb`:** the RAM of the program and its children together (Linux: `VmRSS`; Windows: the working set), or the highest a
  single process had (`VmHWM`, the peak working set) when that is more. It is `null` on macOS.
- **`device_memory_mb`:** the memory of the chosen chip, its own plus the shared, at the highest reading minus before the start. It
  needs a chip whose usage is read (see *Live usage* below), and it counts the other programs on that chip.
- **The time:** `run_s` includes loading the model. For the work alone, the program writes its seconds (`12.5`) in the file named by the
  variable `HW_AI_PROBE_WORK_TIME_FILE`, and they come back as `reported_work_s`. The library cannot check them, only that they are above 0 and
  fit in `run_s`; otherwise the field is `null` and `note` says why. The readings of `usage` are taken in this process, about once a second.
- **Limits:** a program with status `error` is a result (exit code 0 of the command); a wrong option, a missing file or a program that
  does not exist is an error (exit code 2). A program that leaves a child behind holding its output runs until that child ends or the
  time limit. Ending the command itself (Ctrl+C, `SIGTERM`) ends the program too, except on Windows when the command is killed.

## A benchmark in a process of its own

`benchmark_process.run(benchmark, devices, options, ...)` is `run benchmark` for a Python program that cannot afford to hang with a chip
(ADR-0037). It gives the dict of `-o json`.

```python
from hw_ai_probe import benchmark_process
from hw_ai_probe.console import Error

try:
    r = benchmark_process.run('ai', ['gpu.0'], {'seconds': 1, 'backend': 'cuda'}, timeout_s=900, warn=print,
                              log='runs.jsonl', run='bench-01', device='gpu.0', expected_s=300)
except Error as e: print(e.message, e.hint)          # a wrong option, a failure or the time limit
```

- **`options`** are those of the command, with `_` or `-` (`{'size_mb': 64}`); `command` is the program of `run benchmark custom`, a list. That
  benchmark has a limit of its own for the program (`{'timeout_s': 600}` in `options`), which has to fit in the `timeout_s` of the call.
- **`timeout_s`** covers the whole benchmark: the inventory, every chip and every test. Past it, the process and its descendants are ended by
  PID. If the system cannot end one (stuck inside a driver), the error says that it is still running, with its pid. The temporary files it left in the `folder` of the options are removed.
- **`warn`** gets each warning as `{source, problem, hint}` (stderr without it), and `echo` each line of stderr.
- **`env`** adds variables to those of the caller, such as `HW_AI_PROBE_PYTHON_CUDA`; `cwd` is where the relative paths of the options count from.
- **`log`** and `run` record it in a sentinel log. Everything else `sentinel.watch_process` takes goes through: `task`, `device`, `expected_s`,
  `sensors`, `memory`… Without `log`, nothing is written.

## Where the data comes from

- **Windows:** the CPU from the registry and the API (performance and efficient cores; instructions through
  `IsProcessorFeaturePresent`, through NumPy when present, and through leaves 1 and 7 of `cpuid` on a 24-byte W^X page, which are
  enough without NumPy); the driver from the registry; the GPUs from CIM, DXGI and DXCore; memory, disks and audio from CIM.
  Without CIM (a sandbox), the GPUs come from DXGI, the NPU from DXCore and the RAM from the direct API (disks, modules and audio
  are empty, with the `cim` warning). Without DXCore (Windows before 2020), the integrated GPU is inferred from less than 512 MB
  of dedicated memory together with shared memory.
- **Linux:** the memory modules come from the DMI table that the udev of systemd reads and leaves readable without root
  (`/run/udev/data/+dmi:id`, else `udevadm info`); without udev (a container, a distribution without systemd) they are empty and
  the declared bandwidth of the RAM is `null`. The base clock of the CPU comes from `cpufreq`, else from the `@ N GHz` of the
  name, else (in a virtual machine only) from half the `bogomips`, which does not change while the system is on; firmware is rarely
  exposed. A GPU right on the PCI root bus, with no
  bridge above it and no memory of its own reported by the driver, is integrated (`shared_memory: true`), except in a virtual
  machine (ADR-0022).
- **Live usage:** on Windows, every device through the PDH counters and the plugins (temperature and clock of NVIDIA cards,
  matched by PCI address; two identical cards that cannot be told apart get `null`);
  elsewhere, the CPU through `/proc/stat`, `cpufreq` and `hwmon`, and the GPUs and NPUs through the plugins (`nvidia-smi` today;
  without a plugin the fields are `null`).
- **Which card each process is in:** in Python, `gpu_usage.read_now(inventory.collect())` (`from hw_ai_probe import gpu_usage, inventory`)
  lists the processes that compute on the NVIDIA cards, each with its card in `device` (`gpu.0`). A process in two cards has a row for
  each. Without the inventory `device` is `null`, and `backend` and `index` still say the card, as in the `backends` of a device
  (ADR-0040). `memory_used_mb` of a process is `null` on Windows, where the driver does not tell it.
- **`run smoke-test`:** each check runs the installed library in a process of its own, from a temporary folder that goes at the end. The progress goes to
  stderr and the result to stdout. `python -m hw_ai_probe.smoke --help` has more options: another Python, the version expected, what
  changed since another version (ADR-0045).
- **`get device-processes`:** the programs that use each GPU and NPU now, one row for each program in each chip, also the ones that have the chip
  open and idle (ADR-0041). In Python, `device_processes.read()` (`from hw_ai_probe import device_processes`). An empty list means that nobody uses the chips;
  when nothing can be read, it raises `Error` with a hint.
  - On Windows it covers every GPU and NPU, through the counters of each process, in one call for all the chips. The usage is a rate, so
    each call waits 0.5 s between two samples; on a machine with an NVIDIA card, `nvidia-smi` can take longer than that, and the call waits for it.
  - `utilization_pct` is `null` for the programs of a card when its own tool (`nvidia-smi`) says that it is busier than the Windows counters
    show: that load may be of any of them. `get usage` has the % of the whole card.
  - With the screen off in modern standby, Windows was seen to give 0% to a busy integrated GPU; the library cannot tell it from an idle one.
  - `memory_used_mb` is dedicated and `shared_memory_used_mb` is system RAM: an integrated GPU and an NPU use the second. Programs share part of the
    memory, so adding them up can pass the total of the chip. On Windows 10, Microsoft documents that the dedicated memory of a program can
    come out above the real one.
  - On Linux it covers the NVIDIA cards, with the memory and without the usage, and warns about the chips it does not cover.
  - It shows the names of the programs the user runs, without folder or arguments.
- **Free memory:** the memory row of `get usage` has the RAM and, where the system limits what it promises to programs, the commit.
  On Windows a new program fails when `commit_available_mb` ends, even with RAM free. In Python, `usage.system_memory()` gives the four numbers
  in one reading and `usage.free_for_programs_mb()` the smaller of the free ones. On Linux the commit has a value only with
  `vm.overcommit_memory=2`, the only mode with that limit (ADR-0033).
- **`get processes`:** the programs that hold the most memory, by commit on Windows (all of them, without administrator) and by RAM on
  Linux; not on macOS. It shows the names of the programs that are running, never their folder or arguments: look at it before you paste
  it anywhere. The sum of the rows is not the total of the system: memory shared between programs and the one of the drivers is in none.
- **Warnings:** the sources that can fail and show up in `warnings` are `cim`, `cim.gpu`, `dxgi`, `dxcore`, `pdh`,
  `backend <name>`, `cpu` and `memory`; this is common in a sandbox that blocks WMI or PDH (without PDH the usage is `null`, not
  zero).

## Real JSON examples

Outputs of `-o json`, cut short:

```json
// hw-ai-probe get devices -o json
[{"id": "gpu.0", "type": "gpu", "identified": true, "vendor": "NVIDIA", "name": "NVIDIA GeForce RTX 4060 Laptop GPU",
  "model": "pci:10de:28a0", "driver_version": "32.0.16.1060", "memory_mb": 8188, "shared_memory": false,
  "precisions": ["fp32", "fp16", "bf16", "int8", "fp8"],
  "backends": [{"name": "cuda", "index": 0}, {"name": "openvino", "device": "GPU.1"}, {"name": "vulkan", "index": 1}],
  "hint": null, "raw": {"dxgi_index": 1}}, ...]

// hw-ai-probe get usage -o json
[{"device": "memory", "name": "system memory", "utilization_pct": 51.2, "memory_used_mb": 16478, "shared_memory_used_mb": null,
  "memory_mb": 32213, "temperature_c": null, "clock_mhz": null, "commit_available_mb": 3789, "commit_limit_mb": 41429},
 {"device": "gpu.0", "name": "NVIDIA GeForce RTX 4060 Laptop GPU", "utilization_pct": 0.0, "memory_used_mb": 0,
  "shared_memory_used_mb": 0, "memory_mb": 7956, "temperature_c": 53, "clock_mhz": 2010}, ...]

// hw-ai-probe run benchmark ai -o json (one row of devices, the machine and one item of tests)
{"devices": [{"device": "gpu.0", "backend": "cuda", "declared_int8_tops": 98.8, "int8_tops": 86.8, "declared_fp16_tops": 49.4,
   "fp16_tops": 24.5, "declared_memory_bandwidth_gb_s": 256.0, "memory_bandwidth_gb_s": 241.9, "memory_mb": 8188, "score": 2234,
   "llm_1_5b_int4_tok_s": 293.2, "llm_3b_int4_tok_s": 146.6, "llm_7b_int4_tok_s": 62.8, "checked": true, ...}, ...],
 "machine": {"best_score": 2234, "best_device": "gpu.0", "total_score": 2943, "total_int8_tops": 99.43, "total_fp16_tops": 30.76,
   "declared_total_int8_tops": 132.92, "declared_total_fp16_tops": 65.35},
 "tests": [{"device": "cpu.0", "backend": "openvino", "test": "matmul 4096", "precision": "fp16", "runs_as": "fp32",
   "throughput_tops": 0.64, "latency_ms": 302.6, "error_pct": 0.0, "checked": true}, ...], ...}

// hw-ai-probe run benchmark memory --size-mb 32 -o json
{"benchmark": "memory", "device": "memory", "result": {"copy_gb_s": 25.887, "read_write_gb_s": 51.774, "block_mb": 32,
 "repetition_count": 1543, "thread_count": 8}, "elapsed_s": 2.05, "checked": true,
 "check": "sha256 of destination equals sha256 of source (32 MB)"}
```
