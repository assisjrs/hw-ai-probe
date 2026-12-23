# Intel Core Ultra 7 155H · GeForce RTX 4060 Laptop · Arc Graphics · AI Boost NPU (Windows 11)

A reference machine (see [the README](README.md) for what this is and how it was validated). Validated on 2026-12-14 with
hw-ai-probe 0.3.1 from the repository (`python -m hw_ai_probe`, commit `c20e959`), on Python 3.14.7.

Why it is a reference: a 2024 laptop with all four kinds of chip the library knows (CPU, a discrete GPU, an integrated GPU and an
NPU), a hybrid CPU (6 performance and 10 efficient cores) and a current NVIDIA driver. The NPU and the integrated GPU share the
system RAM with the CPU, so this machine also exercises the memory domains of the machine score.

## Hardware

| Part | Model | Notes |
|---|---|---|
| OS | Windows 11 Home, build 26300, x86-64 | |
| CPU (`cpu.0`) | Intel Core Ultra 7 155H (Meteor Lake) | 16 cores (6 performance + 10 efficient), 22 threads, 24 MB cache; base clock read as 2995 MHz; up to AVX2, FMA, F16C, AVX-VNNI (no AVX-512) |
| GPU (`gpu.0`) | NVIDIA GeForce RTX 4060 Laptop GPU, PCI `10de:28a0` | 8188 MB GDDR6, 128-bit; compute capability 8.9 (Ada, `sm_89`); PCIe 4.0 x8; driver 610.60 (Windows 32.0.16.1060) |
| GPU (`gpu.1`) | Intel Arc Graphics (integrated), PCI `8086:7d55` | shared memory (18432 MB reported); driver 32.0.101.9028 |
| NPU (`npu.0`) | Intel AI Boost, PCI `8086:7d1d` | shared memory; driver 32.0.100.4841 |
| RAM | 2 × 16 GB DDR5-5600 | 32213 MB visible; 89.6 GB/s declared; about 74% in use by other programs during the validation |
| Disk | Micron 2550 NVMe, 1 TB | |

## AI runtimes

Each runtime lives in its own Python environment; the library found them with `set python-search <folder of the environments>`.

| Runtime | Installed | What it sees here |
|---|---|---|
| PyTorch 2.7.1 + CUDA 12.8, NumPy 2.3.5, Python 3.12.16 | yes (the first environment with `torch` in the search folder) | `gpu.0` as `cuda:0` |
| OpenVINO 2026.5.0 + NumPy 2.5.5, Python 3.12.16 | yes | all four chips: `CPU`, `GPU.0` (the Arc), `GPU.1` (the RTX 4060, through its OpenCL driver) and `NPU` |
| ONNX Runtime 1.24.4 with DirectML + NumPy 2.5.5 + ONNX 1.23.2, Python 3.12.16 | yes, in an environment of its own added to the search folders (`set python-search <folder> --add`) | both GPUs: `directml:1` the RTX 4060, `directml:0` the Arc (the DXGI order of this laptop) |
| wgpu 0.33.0 + NumPy 2.5.5, Python 3.12.16 | yes, in an environment of its own in the same search folder | both GPUs through Vulkan (`vulkan:0` the Arc, `vulkan:1` the RTX, from `vulkaninfo`); bandwidth only (ADR-0024) |

## Expected vs found

| Command | Expected | Found |
|---|---|---|
| `version`, `help`, `api-resources` (also `-o json`) | name, version, every verb and resource | as expected (0.3.1; 13 commands plus the built-in ones) |
| `explain <resource>` for each resource, `explain <unknown>` | the meaning of each field; an unknown resource is an error with a hint | as expected; the singular aliases (`device`, `run`) give the same text |
| `completion powershell`, `completion bash`, `completion zsh` | a Tab-completion script for `hw-ai-probe` and `hw`; an unknown shell is an error | as expected |
| `get devices -o wide` | `cpu.0`, `gpu.0` (the card with the most dedicated memory), `gpu.1`, `npu.0`; backends per chip; a hint where a chip has none | as expected, in 2-3 s. Without the runtimes: `gpu.0` `cuda:0, vulkan:1` (from the driver), `gpu.1` `vulkan:0`, `npu.0` with the OpenVINO hint, and `gpu.1` with the hint for TOPS and score (`directml` or `openvino`), since Vulkan measures its bandwidth only. With them: `cpu.0` `openvino:CPU`, `gpu.0` adds `openvino:GPU.1`, `gpu.1` `openvino:GPU.0`, `npu.0` `openvino:NPU`; with DirectML too, `gpu.0` adds `directml:1` and `gpu.1` `directml:0`; and the precisions of the Arc (`fp32, fp16, int8`) and the NPU (`fp16, int8`) |
| `describe device <id>`, unknown id, missing id | every field of the device; an error with a hint | as expected |
| `scan devices`, `scan devices --file <new folder>/inv.json` | the inventory shown or written, missing folders created | as expected (4 devices, RAM modules, disk, 6 sound devices, `warnings: []`) |
| `get capability -o wide` | declared TOPS, bandwidth and AI memory per chip, with the source | as expected; the Arc and the NPU have declared TOPS only with OpenVINO installed (`DEVICE_GOPS`), see the table below |
| `get usage` | memory, CPU and each GPU and NPU now | as expected, except the CPU temperature (none on this machine) and the RTX memory size (7956 MB here, 8188 MB in `get devices`), see Problems |
| `get config`, `set backend-python`, `set python-search` (also `--add`) | reads and writes the configuration; an unknown backend, a missing argument, a missing Python or folder is an error with a hint | as expected |
| `get skill`, `get skill --file <path>` | the skill printed, or written with missing folders created | as expected; the file is equal to `hw_ai_probe/agent_skill.md` |
| `run benchmark memory` (also `--size-mb 512 -o json`) | GB/s of a checked copy | as expected (below) |
| `run benchmark disk --folder <new folder>` (also `--size-mb 1024 --file <f.json>`); without `--folder`; `memory --folder` | MB/s of a checked write and unbuffered read, the folder created; the two errors with hints | as expected; the test file is removed, the folder stays |
| `run benchmark ai` | each chip measured by a runtime, or a row that says what to install | all four chips measured and checked in 404 s (below). Without any runtime: every chip unmeasured in 2 s, with `problem` and `hint`; before the fix, the hint of the Arc offered CUDA (see Problems) |
| `run benchmark ai gpu.0 gpu.1 --backend directml` | both GPUs measured by DirectML only; a wrong result is rejected by the check | both measured and checked in 64 s, each with its own numbers (the RTX at 71 °C while measured: the adapter goes by its LUID, see CHANGELOG.md, 0.4.0); on the Arc, the two fp16 matmuls gave wrong results and were rejected (below) |
| `run benchmark ai gpu.0 gpu.1 --backend vulkan` | the bandwidth of each GPU, checked; no TOPS and no score, but `checked: true` and the LLM ceilings | as expected, in 25 s (below) |
| `run benchmark ai gpu.1` with OpenVINO, DirectML and Vulkan installed | every runtime measures; the chip keeps a runtime that measured compute | as expected: OpenVINO kept (score 783), the DirectML and Vulkan tests listed in `tests` |
| `run benchmark ai` errors (`--backend bogus`, `gpu.9`, `--seconds abc`), `run benchmark bogus` | `error:` + `hint:`, exit code 2 | as expected |
| `get runs`, `get health`, `logs run` | the state of each run; `out_of_memory`, `nonzero_exit` and `timeout` classified; temperatures with `sensors`; a run whose process is gone becomes `lost` | as expected: a run that ends well (`ok`, 0.9 s, `gpu.0:53`), one that raises a CUDA out-of-memory (`out_of_memory`), a command that printed `working` and exited with 3 (`exit code 3: working`), a command stopped after 2 s (`timeout`, exit code 124), and a run whose process exited without an end event (`running` for the first 60 s, then `lost`) |
| errors (unknown option, output format, verb, resource, device, run; `--` with a command; a missing or absent `--log`) | `error:` + `hint:`, exit code 2 (`-o json`: `{"error", "hint"}`) | as expected |

## Measured

On 2026-12-14, on AC power with the `balanced` Windows power plan, the GPUs idle, about 24 GB of the 32 GB of RAM in use by
other programs. `run benchmark ai` measured the four chips in one run of 404 s (`cpu.0`, `gpu.1` and `npu.0` with OpenVINO,
`gpu.0` with CUDA; OpenVINO also measured `gpu.0`, far below CUDA).

| Benchmark | Result |
|---|---|
| `run benchmark memory` (192 MB block, 8 threads) | 29.6 GB/s copy (59.3 GB/s read + write), checked; 31.9 GB/s with a 512 MB block |
| `run benchmark disk` (256 MB file, NVMe) | 1692 MB/s write (with fsync), 3757 MB/s read (unbuffered), checked; 1920 / 3753 MB/s with a 1024 MB file |
| `run benchmark ai`, `cpu.0` (OpenVINO) | 2.26 TOPS int8, 0.68 TOPS fp16 (runs as fp32), 74.0 GB/s bandwidth (512 MB), startup 1.5 s, score 649; checked |
| `run benchmark ai`, `gpu.0` (CUDA) | 84.85 TOPS int8, 25.11 TOPS fp16, 248.2 GB/s bandwidth, 12.5 GB/s transfer, startup 2.8 s, memory released, score 2254, peak 79 °C; checked |
| `run benchmark ai`, `gpu.1` (OpenVINO) | 6.81 TOPS int8, 3.14 TOPS fp16, 48.6 GB/s bandwidth (64 MB), startup 2.2 s, score 787; checked |
| `run benchmark ai`, `npu.0` (OpenVINO) | 4.61 TOPS int8, 2.62 TOPS fp16, 48.5 GB/s bandwidth (128 MB), startup 11.4 s (compile 10.4 s), score 693; checked |
| machine | best score 2254 (`gpu.0`), total 3041 (`gpu.0` plus the best of the shared-RAM domain, the Arc at 787); 98.53 TOPS int8 and 31.55 TOPS fp16 in all, against 132.92 and 65.4 declared |

No CPU temperature was read (see Problems), so every `peak_cpu_temperature_c` is null; the Arc and the NPU have no sensor of
their own.

Per test (checked against NumPy on the CPU; `gpu.0` with CUDA against PyTorch on the CPU):

| Test | Precision | `cpu.0` | `gpu.0` (CUDA) | `gpu.1` | `npu.0` |
|---|---|---|---|---|---|
| matmul 4096 | fp16 | 0.65 TOPS (fp32) | 24.5 TOPS | 3.14 TOPS | 2.52 TOPS |
| matmul 4096 | int8 | 2.1 TOPS | 80.13 TOPS | 1.45 TOPS | 3.55 TOPS |
| matmul LLM prefill (512×4096; CUDA 512×8192) | fp16 | 0.61 TOPS | 23.81 TOPS | 3.0 TOPS | 2.36 TOPS |
| matmul LLM prefill | int8 | 2.06 TOPS | 70.98 TOPS | 2.77 TOPS | 4.61 TOPS |
| matmul 8192 (CUDA only) | fp16 / int8 | — | 23.4 / 84.85 TOPS | — | — |
| conv3x3 512ch 28x28 (CUDA batch 8) | fp16 | 0.68 TOPS | 25.11 TOPS | 2.8 TOPS | 2.62 TOPS |
| conv3x3 512ch 28x28 | int8 | 2.26 TOPS | — | 6.81 TOPS | 4.07 TOPS |
| attention 32 heads × 512 × 128 (CUDA batch 8) | fp16 | 0.58 TOPS | 14.87 TOPS | 0.71 TOPS | 0.96 TOPS |
| int4 LLM decode 16384×8192 (64 MB) | int4 | 47.4 GB/s | not measured (PyTorch has no native int4 matmul) | 68.9 GB/s | 40.1 GB/s |
| matrix × vector 64 / 128 / 256 / 512 MB | fp16 | 66.4 / 62.8 / 67.1 / 74.0 GB/s | 232.2 / 243.5 / 245.5 / 248.2 GB/s | 48.6 / 46.8 / 7.1 / 7.5 GB/s | 42.0 / 48.5 / 39.1 / 47.7 GB/s |

The int8 errors are 1.6-1.9% on every OpenVINO chip (the int8 quantisation) and exact on CUDA; the fp16 errors stay below 1%. On
the Arc, the first int8 matmul of each shape (output in f16) overflowed and was rejected by the check, and the same shape with an
fp32 output passed. On `gpu.0`, the fp16 matmuls with fp16 accumulation reached 37.1 TOPS (error 0.3-0.5%); by design they are
listed but do not count for the chip, which keeps the fp32-accumulation rate (25.1 TOPS).

Measured against declared: `cpu.0` int8 2.26 of 4.22 TOPS (54%), fp16 0.68 of 1.05, bandwidth 74.0 of 89.6 GB/s (83%);
`gpu.0` int8 84.85 of 98.8 (86%), fp16 25.11 of 49.4 (51%: GeForce tensor cores run fp16 with fp32 accumulation at half rate),
bandwidth 248.2 of 256 (97%); `gpu.1` int8 6.81 of 18.43 (37%), fp16 3.14 of 9.22 (34%), bandwidth 48.6 of 89.6 (54%); `npu.0`
int8 4.61 of 11.47 (40%), fp16 2.62 of 5.73 (46%), bandwidth 48.5 of 89.6 (54%).

### DirectML (`--backend directml`)

Run the same day, in 64 s, with the GPUs idle (checked against NumPy by the maxima and sums of each row/channel):

| Test | Precision | `gpu.0` RTX 4060 | `gpu.1` Arc |
|---|---|---|---|
| matmul 4096 | fp16 | 30.27 TOPS, error 0.33% | wrong result (error 1986%), rejected |
| matmul 4096 | int8 | 4.64 TOPS, exact | 0.23 TOPS, exact |
| matmul 512x4096 (LLM prefill) | fp16 | 26.48 TOPS | wrong result (error 764%), rejected |
| matmul 512x4096 (LLM prefill) | int8 | 4.38 TOPS | 0.22 TOPS |
| conv3x3 512ch 28x28 | fp16 | 12.38 TOPS | 1.74 TOPS, error 0.99% |
| matrix × vector 256 / 512 MB | fp16 | 184.9 / 228.8 GB/s | 22.8 / 71.1 GB/s |
| chip | | int8 4.64, fp16 30.27, 228.8 GB/s, startup 3.2 s, score 1394, peak 71 °C | int8 0.23, fp16 1.74, 71.1 GB/s, startup 5.4 s, score 460 |

Against the other runtimes: on the RTX, DirectML's fp16 matmul (30.3 TOPS, with the 0.3% error of fp16 accumulation) beats the
fp32-accumulation rate of CUDA (25.1), but its int8 (`MatMulInteger`) reaches only 4.6 TOPS against 84.9 with CUDA, so CUDA keeps
the best score (2254 against 1394). On the Arc, DirectML's bandwidth (71.1 GB/s at 512 MB, 79% of the RAM) is higher than
OpenVINO's (48.6 GB/s), but its int8 is 30× slower and its fp16 matmul is wrong; OpenVINO keeps the best score (787 against 460).
DirectML reports neither `int8_runs_as` nor `release_s`, as documented.

### Vulkan (`--backend vulkan`, ADR-0024)

Run the same day in 25 s, matrix × vector in fp32 in a compute shader, checked against NumPy (relative error 0.0000):

| Chip | 256 MB | 512 MB | Bandwidth kept | Declared | Other runtimes | LLM ceilings (tok/s) |
|---|---|---|---|---|---|---|
| `gpu.0` RTX 4060 | 225.8 GB/s | 241.8 GB/s | 241.8 GB/s (94%) | 256.0 | CUDA 248.2, DirectML 228.8 | 1.5B 293.1, 3B 146.5, 7B 62.8 |
| `gpu.1` Arc | 68.7 GB/s | 68.7 GB/s | 68.7 GB/s (77%) | 89.6 | OpenVINO 48.6, DirectML 71.1 | 3B 41.6, 7B 17.8, 14B 8.9 |

Both rows are `checked: true` with int8 and fp16 `null` ("not measured by vulkan") and no score. With only wgpu installed, the
Arc's row also has a `hint` for TOPS and score (DirectML or OpenVINO); with `--backend vulkan`, none. On the Arc, Vulkan holds about
69 GB/s at both sizes, where OpenVINO and DirectML fell to 7 and 23 GB/s at some sizes.

### LLM size band (ADR-0021)

Ceilings in tokens/s, int4, from each chip's best checked bandwidth (the higher of `memory_bandwidth_gb_s` and any checked
`int4 LLM decode` test of that runtime; the three largest sizes that fit its memory with 1 GB left):

| Chip | Memory | Bandwidth | Band | tok/s |
|---|---|---|---|---|
| `cpu.0` | 32213 MB | 74.0 GB/s | 7B, 14B, 32B | 19.2, 9.6, 4.2 |
| `gpu.0` RTX 4060 Laptop | 8188 MB | 248.2 GB/s | 1.5B, 3B, 7B | 300.8, 150.4, 64.5 |
| `gpu.1` Arc | 18432 MB | 48.6 GB/s (68.9 GB/s int4 decode) | 3B, 7B, 14B | 41.8, 17.9, 8.9 |
| `npu.0` AI Boost | 16106 MB | 48.5 GB/s | 3B, 7B, 14B | 29.4, 12.6, 6.3 |

### The other chip benchmarks (2026-12-23, ADR-0026 to ADR-0029)

Windows 11 build 26300, on AC power, balanced profile, chips idle. Drivers: RTX 617.48, Arc 32.0.101.9150, NPU 32.0.100.5540.
OpenVINO 2026.5.1, PyTorch 2.11.0+cu128, ffmpeg 9.1, Python 3.12.

`run benchmark concurrency --copies 2` (every row `checked`, no limit found up to 2 copies):

| Asked | Chip | `copy_memory_mb` | `memory_used_mb`, 1 / 2 copies | total TOPS, 1 / 2 copies |
|---|---|---|---|---|
| `--memory-mb 500` | `gpu.1` Arc | 531 | 531 / 995 | 3.042 / 3.002 |
| `--memory-mb 500` | `npu.0` | 510 | 510 / 866 | 2.114 / 2.217 |
| `--memory-mb 500` | `cpu.0` | 647 | 647 / 1330 | 0.456 / 0.537 |
| `--memory-mb 500` | `gpu.0` RTX | 679 | 679 / 1486 | 24.311 / 18.405 |
| `--memory-mb 2000` | `gpu.1` Arc | 2015 | 2015 / 4057 | 2.972 / 2.819 |
| `--memory-mb 2000` | `gpu.0` RTX | 2215 | 2215 / 4558 | 24.222 / 18.357 |
| none | `cpu.0` | 156 | 156 / 260 | 0.497 / 0.535 |
| none | `gpu.0` RTX | 295 | 295 / 590 | 24.248 / 18.221 |
| none | `gpu.1` Arc | 305 | 305 / 527 | 3.118 / 3.020 |
| none | `npu.0` | 149 | 149 / 222 | 2.074 / 2.238 |

These rows were measured in modern standby (screen off). With the screen on, two copies on the RTX add up to about 21 TOPS (see the
open points below).

`run benchmark vram` (RTX only): 6912 MB usable of 8187 (7106 free), `limited_by: spill`; 47.1 GB/s at the last full-speed step and
6.5 GB/s past it. That rate is the reading of everything kept, a spill detector, not the bandwidth of the card (248 GB/s in `ai`).

`run benchmark image`, 1080p frames per second:

| Chip | blur | sharpen | glow | vignette | all in a row | `checked` |
|---|---|---|---|---|---|---|
| `cpu.0` (openvino) | 25.1 | 129.7 | 63.5 | 289.4 | 35.9 | true |
| `gpu.0` RTX (cuda) | 152.3 | 198.2 | 233.8 | 372.7 | 80.2 | true |
| `gpu.1` Arc (openvino) | 112.0 | 135.6 | 177.9 | 376.3 | 62.2 | true |
| `npu.0` (openvino) | – | 25.7 | 3.7 | 72.2 | 2.1 | false |

`run benchmark video --folder <folder>`, encode / decode frames per second (SSIM); all nine tests `checked`, the folder empty afterwards:

| Chip | H.264 | HEVC | AV1 |
|---|---|---|---|
| `cpu.0` (software) | 110.4 / 422.1 (96.95%) | 31.0 / 469.6 (97.41%) | 191.3 / 307.2 (97.32%) |
| `gpu.0` RTX (nvenc) | 993.4 / 537.4 (97.31%) | 757.8 / 2027.0 (97.42%) | 819.7 / 1010.6 (97.44%) |
| `gpu.1` Arc (qsv) | 117.3 / 626.6 (97.39%) | 151.6 / 533.4 (97.39%) | 110.6 / 659.0 (97.37%) |

## Declared capability

| Device | int8 TOPS | fp16 TOPS | Bandwidth GB/s | AI memory MB | Source |
|---|---|---|---|---|---|
| `cpu.0` | 4.22 | 1.05 | 89.6 | 32213 | estimate from physical cores × base clock × instructions; bandwidth from the RAM |
| `gpu.0` | 98.8 | 49.4 | 256.0 | 8188 | driver: SM count × clock × the per-SM dense rate of compute capability 8.9 |
| `gpu.1` | 18.43 | 9.22 | 89.6 | 18432 | OpenVINO `DEVICE_GOPS` (none without OpenVINO); bandwidth from the RAM |
| `npu.0` | 11.47 | 5.73 | 89.6 | 16106 | OpenVINO `DEVICE_GOPS` (none without OpenVINO); bandwidth from the RAM; memory: half the RAM |

## Problems found

Fixed (see CHANGELOG.md, 0.4.0):

- `runs_as` of the NPU's matrix × vector rows was `f16`, where every other row says `fp16` or `fp32`: when OpenVINO does not
  report the execution precision (the NPU), the measurement fell back to the raw OpenVINO type name of the precision hint. It is now
  `fp16`.
- Without any runtime, the hint for the Arc (`gpu.1`) in `run benchmark ai` was "install cuda or directml or openvino", and CUDA
  cannot run on it. Each measuring plugin now says which chips it accepts (`can_measure`), and the hint names only those runtimes:
  DirectML or OpenVINO for the Arc. Since Vulkan measures the bandwidth (ADR-0024) and the Arc lists it, its hint suggests `wgpu`
  and NumPy for bandwidth, and also points to `directml` or `openvino` for TOPS and score.
- In `get devices` the Arc with only Vulkan had no hint (Vulkan counts as a backend). It now has the hint for TOPS and score:
  `directml` or `openvino`.

Fixed (see CHANGELOG.md, Unreleased; found while the chip benchmarks were being validated here, before any release had them):

- `run benchmark concurrency --memory-mb 500` took 1552 MB per copy on the Arc and 1939 MB on the NPU: the job counted the size of
  its matrices, and the runtime keeps each one more than once. The memory is now read while the first copy is filled.
- `copy_memory_mb` of the CPU came out 0 with one copy: the free RAM of the system went up while the copy got ready. It is now at
  least what the process of the copy holds.
- `run benchmark video` failed on the Arc in the three codecs (`Error creating a MFX session: -9`): the adapter number of the
  inventory (1) was not the one ffmpeg uses (0; it changes with the order in which the process loads the drivers), and the
  `hwupload` step failed on the right adapter too (`Could not create the texture (80070057)`).
- `run benchmark image` gave no answer on the NPU: the blur did not finish compiling, and the other effects were lost with it.

Open:

- No CPU temperature: the ACPI thermal zone this library reads on Windows (`MSAcpi_ThermalZoneTemperature`) is not supported by
  this laptop's firmware, so `get usage` and every `peak_cpu_temperature_c` are null. This is the documented behaviour; it means
  the CPU and the two chips that share its die (Arc, NPU) have no temperature here. Other sources tried without administrator
  rights, none with a reading: the `Thermal Zone Information` performance counter (absent), `Win32_TemperatureProbe` (5 probes,
  all without a reading), Level Zero Sysman (`ze_loader.dll` of the Intel driver: the Arc, no temperature sensor), the Intel
  Graphics Control Library (`ControlLib.dll`: the Arc reports clock, energy and activity, not its temperature) and the vendor's
  WMI namespace (access denied).
- DirectML on the Arc: both fp16 matmuls give wrong results (the check rejects them; the fp16 convolution and every int8 test
  are right), with driver 32.0.101.9028. Not a library defect; whether another driver fixes it was not checked.
- `memory_mb` of the RTX 4060 is 8188 in `get devices` and `get capability` but 7956 in `get usage` (the total minus the 232 MB the
  driver reserves, as `nvidia-smi` shows it): the same field with two values.
- The Arc's bandwidth falls from 48 GB/s (64 and 128 MB) to about 7 GB/s (256 and 512 MB), with 74% of the RAM in use by other
  programs; the chip keeps the 64 MB result. Not investigated: it should be measured again with the RAM free.
- `run benchmark image` on the NPU: the blur alone does not compile within 60 s and is left out, so the row is not `checked`; the
  chain of all effects, which has the same blur in it, compiles and passes (2.1 fps). Not investigated.
- `run benchmark concurrency --memory-mb 500` took 647 MB per copy on the CPU and 679 MB on the RTX (2215 MB for 2000 on the RTX):
  never below what was asked, but up to about 180 MB above it. On the RTX the second pair of matrices takes 32 MB and the next ones
  64 MB each, and the copy was filled in one step from that first slope. The filling now reads the memory again before each
  doubling; these numbers were not measured again here after that change.
- In modern standby (screen off, on AC power, programs still running) the machine measures differently. Two copies on the RTX added up to
  17.7 to 18.4 TOPS in standby (20 readings) and 20.7 to 21.7 with the screen on (24 readings), at the same clock, power and
  temperature; one copy alone gives about 24 in both. The Windows counters show 0% usage for the Arc in standby while it runs a job
  that shows 98 to 100% with the screen on. Why Windows does this was not found. One reading of 18.6 with the screen on, while other
  programs were running, was not repeated.
- The Windows counters have no CUDA engine for the RTX: under a load that nvidia-smi shows at 98%, every engine of the card is at 0%.
  `get usage` takes the higher of the two.
- `raw.dxgi_index` of the Arc is 1 in the inventory, while a fresh process that has not loaded the NVIDIA driver sees it as adapter 0.
