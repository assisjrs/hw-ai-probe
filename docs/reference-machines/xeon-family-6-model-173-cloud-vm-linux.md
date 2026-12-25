# Intel Xeon (family 6, model 173) · cloud virtual machine (Linux)

A reference machine (see [the README](README.md) for what this is and how it was validated). Validated on 2026-12-13 with
hw-ai-probe 0.3.1 plus the fixes listed below (unreleased at the time), on Python 3.13. It has not been validated again since:
what was added afterwards (the Vulkan and DirectML measurements, the LLM size band of ADR-0021) was not run here.

Why it is a reference: the only server CPU and the only virtual machine on the list. It has no GPU and no NPU, no `cpufreq`
and no DMI table (so no RAM modules), a very large cache from the host and little RAM for it, and its CPU has AMX and AVX-512
with FP16. The library has to describe a CPU-only machine from what a hypervisor lets through, and measure it without running
out of memory.

## Hardware

| Part | Model | Notes |
|---|---|---|
| OS | Linux, x86-64 (cloud virtual machine) | the distribution and the kernel were not recorded |
| CPU (`cpu.0`) | Intel Xeon, family 6, model 173 | 4 vCPUs; AMX (int8, bf16), AVX-512 with FP16, VNNI; 504 MB of L3 from the host; no `cpufreq` |
| GPU, NPU | none | |
| RAM | 16 GB | no swap; no DMI table, so no memory modules in the inventory |

## AI runtimes

| Runtime | Installed | What it sees here |
|---|---|---|
| OpenVINO 2026.5 | yes, in its own environment (`set backend-python openvino <python>`) | the CPU |
| PyTorch with CUDA, Vulkan, ONNX Runtime with DirectML | no | no GPU on this machine |

## Expected vs found

The table per command was not recorded for this machine; the validation was a sweep of every command, 95 checks with no
failure:

- the 13 commands of `api-resources`, plus `version`, `help`, `completion` and `explain` of each resource, in `table`, `wide`
  and `json`;
- every JSON output and every file written (`scan devices`, the benchmarks) checked against `contract.json`;
- the error paths (unknown command, device, option and format, a `--log` that does not exist): exit code 2 and
  `{"error", "hint"}`.

`get devices` showed `cpu.0` with `base_clock_mhz` 2300, `cache_mb` 504.0, `precisions` fp32, fp16, bf16, int8, and the
`openvino` backend.

## Measured

On 2026-12-13. The machine shares its host: between runs, int8 varied from 5.3 to 5.8 TOPS and the bandwidth from 38 to
49 GB/s.

| Benchmark | Result |
|---|---|
| `run benchmark memory` (4 threads) | 23.6 GB/s copy (47.2 GB/s read + write), checked by sha256 |
| `run benchmark disk` | 863 MB/s write, 1495 MB/s read without the OS cache, checked by sha256 |
| `run benchmark ai` (`cpu.0`, OpenVINO, 1024 MB matrix) | int8 5.32 TOPS, fp16 3.71 TOPS, bandwidth 48.9 GB/s, int4 9.6 GB/s of weights; score 754; all checked |
| LLM tokens/s ceiling in int4 (`cpu.0`) | 29.6 for 3B, 12.7 for 7B, 6.4 for 14B |

## Declared capability

| Device | int8 TOPS | fp16 TOPS | Source |
|---|---|---|---|
| `cpu.0` | 18.84 | 9.42 | estimate from cores × base clock × instructions (4 cores × 2.3 GHz × AMX) |

The declared bandwidth and the AI memory were not recorded.

## Problems found

Fixed (see CHANGELOG.md, 0.4.0):

1. **The OpenVINO measurement ran out of memory.** With 504 MB of L3 the bandwidth matrix is 1024 MB, the measurement passed
   13 GB of RAM and the system killed it; the row of the chip said only "timeout or crash". Only the sizes that fit the free RAM
   are measured now (ADR-0014).
2. **`base_clock_mhz` was `null` without `cpufreq`,** and with it the declared TOPS of the CPU. Inside a hypervisor it now comes
   from the name of the CPU or from `/proc/cpuinfo`.
3. **`precisions` did not list `fp16`** on a CPU with `avx512_fp16`.
4. **`run benchmark ai` without a runtime did not say why in the table:** the row of the chip showed only `-`; the table now has
   the `problem` and `hint` columns.
5. **A `--log` that does not exist was not an error:** `get runs`, `get health` and `logs run` answered `healthy: True` with no
   runs.
6. **`run benchmark memory` and `disk` accepted `--file` and wrote nothing.**

Open:

- Not validated again after 2026-12-13 (see the top of this file).
- **The int4 test counted weights the runtime had unpacked.** Compiling the int4 model on this CPU took about 8× the int4 weights
  in RAM (512 MB of weights: the process went from 0.6 to 4.7 GB) while the compiled model showed them in `i4`, so the
  9.6 GB/s above is counted at half a byte per weight. On a similar virtual machine
  (Xeon family 6, model 207, also with AMX and AVX-512 FP16; OpenVINO 2026.5.1; 2026-12-25) the cause was the fp16 the test asks for,
  not AMX: the test now repeats in fp32, where the weights stay in int4 (ADR-0034), and gave 34.9 and 35.6 GB/s there, checked, with
  1024 MB of weights. Expected here on the next run: the same, with a note giving the RAM the fp16 try took. Not run again on this
  machine yet.
