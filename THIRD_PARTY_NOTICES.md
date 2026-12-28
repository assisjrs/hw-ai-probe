# Third-party licenses

hw-ai-probe is licensed under MIT ([LICENSE](LICENSE)). The core uses only the Python standard library: **no third-party code is
distributed with, embedded in or linked to the library.** The items below are programs and libraries that the library **looks for
and calls at run time, if they are already installed** on the machine (the backend plugins and the system collectors), and the
development tools. Each one follows its own license, which applies to whoever installs it.

## Used at run time, when present (optional)
| Item | What for | How the library uses it | License |
|---|---|---|---|
| OpenVINO (Intel) | backend `openvino`: CPU, GPU and NPU devices, and their measurements (`run benchmark ai`, `concurrency` and `image`) | imports the `openvino` module in this Python or in another configured environment | Apache-2.0 |
| ONNX Runtime (+ DirectML) | backend `directml`: GPUs on Windows, and their AI measurement (`run benchmark ai`) | imports `onnxruntime` in this Python or in another environment; measures by running a script in the Python that has DirectML | MIT |
| ONNX (`onnx` package) | builds the test models of the DirectML measurement | imported by the measuring script, in the DirectML Python | Apache-2.0 |
| NumPy | CPU instruction sets (FMA, F16C, AVX-512…) on Windows; data and checks of the OpenVINO, DirectML and Vulkan measurements | imports `numpy`, when present, only to read what it detects; imported by the measuring scripts, in the runtime's Python | BSD-3-Clause |
| nvidia-smi (NVIDIA driver) | backend `cuda` and live usage of NVIDIA GPUs | runs the program that comes with the driver | proprietary (NVIDIA), part of the driver; not distributed |
| PyTorch (with CUDA) | the AI, concurrency, memory and image measurements of NVIDIA cards (`run benchmark ai`, `concurrency`, `vram` and `image`) | runs a script in the Python that has `torch` (the configured one or one found by the search) | BSD-3-Clause |
| CUDA driver API (`nvcuda.dll` / `libcuda.so.1`, NVIDIA driver) | the declared TOPS and bandwidth of NVIDIA cards (`get capability`) | loads the library that comes with the driver and reads the card's attributes | proprietary (NVIDIA), part of the driver; not distributed |
| ffmpeg | the video measurement of each chip (`run benchmark video`) | runs the program found in the `PATH`, with the encoders and decoders it was built with | LGPL-2.1-or-later or GPL-2.0-or-later, depending on the build (only run, not linked) |
| vulkaninfo (Vulkan SDK / Khronos) | backend `vulkan` | runs the program | Apache-2.0 |
| wgpu (wgpu-py and wgpu-native) | the GPU bandwidth measurement through Vulkan (`run benchmark ai`) | runs a script in the Python that has `wgpu` | BSD-2-Clause (wgpu-py); MIT or Apache-2.0 (wgpu-native) |
| rocm-smi (AMD ROCm) | backend `rocm` | runs the program | MIT |
| Windows: PowerShell, `Get-CimInstance`, registry, kernel32, DXGI, DXCore, graphics kernel (gdi32), performance counters (PDH), device manager (cfgmgr32), power management (powrprof), process memory (psapi, ntdll), `taskkill` | inventory, usage, power and memory of the processes on Windows; stopping a watched run; the RAM of the OpenVINO measurement | calls operating system components | Windows components (Microsoft) |
| Linux: `/proc`, `/sys`, `lspci` (pciutils), `lscpu` (util-linux), `env` (coreutils), `udevadm` (systemd) | inventory, usage and power on Linux; the memory modules (DMI table) | reads system files; runs `lspci`, `lscpu` (only when `/proc/cpuinfo` does not name the CPU; through `env`, for its English labels) and `udevadm`, when present | `lspci`: GPL-2.0; `lscpu`: GPL-2.0-or-later; `env`: GPL-3.0-or-later; `udevadm`: GPL-2.0-or-later (only run, not linked) |
| macOS: `sysctl`, `system_profiler`, `vm_stat`, `ps` | inventory, memory usage and the processes of a run on macOS, and backend `metal` | runs system programs | macOS components (Apple) |

## Development (not shipped in the package)
| Item | What for | License |
|---|---|---|
| pytest | running the tests | MIT |
| setuptools | building the package | MIT |
| build | building the wheel and the sdist (CI and publishing) | MIT |
| twine | checking the package before publishing | Apache-2.0 |
| GitHub Actions: `actions/checkout`, `actions/setup-python`, `actions/upload-artifact`, `actions/download-artifact` | CI and publishing workflows | MIT |
| `pypa/gh-action-pypi-publish` | publishing to PyPI and TestPyPI | BSD-3-Clause |

Whoever adds a plugin, a dependency or a new tool adds its line here; a guard in `tests/guards/test_package.py` checks that every
module, program and library the code calls, and every build and CI tool, is named here.
