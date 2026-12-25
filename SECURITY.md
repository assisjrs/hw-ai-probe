# Security

## How to report a vulnerability
Do not open a public issue. Use GitHub's private reporting: on the repository page
(https://github.com/assisjrs/hw-ai-probe), **Security** tab → **Report a vulnerability** (the repository's security advisories).
Describe what happens, on which system and version, and how to reproduce it; the answer comes through the same channel.

## What the library does that matters to whoever assesses its security
- **Fixed machine code on Windows x64.** To read the CPU's instruction sets, it runs a 24-byte snippet (the `cpuid`), written
  to a memory page that is first writable and then becomes executable, never both at the same time (W^X). If the system blocks
  this, the library goes on without that datum, silently (ADR-0009).
- **Runs other Python interpreters.** To probe the AI runtimes (OpenVINO, CUDA and others), it runs the Pythons the user has
  configured, always with `-I` (neither the current directory nor environment variables on the import path) and with a time
  limit (ADR-0002). It never looks for a Python the user did not point to, and it never installs anything.
- **Never uses the network.** No module imports anything network-related, and a test guard checks this (ADR-0003).
- **Turns off the telemetry of the runtimes it runs.** Some AI runtimes have their own telemetry (OpenVINO tries to send a usage
  event to an analytics server when it is imported, and so do the current builds of ONNX Runtime, which also keep a device id in the user's
  cache folder). The library uses each one's official opt-out: every probe and measurement runs with `OPENVINO_TELEMETRY_OPTOUT=1` and
  `ORT_DISABLE_TELEMETRY=1`, without changing a value the environment already sets, and the DirectML measurement script calls ONNX
  Runtime's `disable_telemetry_events()` before each session (ADR-0023).
- **Writes only where it is told to** (`--file`, `--folder`, `--log`), and the output carries no person or computer names nor
  the home folder (ADR-0012).
