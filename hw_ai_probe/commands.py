"""Console commands of the hardware library: get/describe/scan devices and run benchmark. The inventory comes from a function
(injectable in tests); nothing is written except where the caller says so (--file)."""
import contextlib, errno, json, os, re, shlex, signal, sys, tempfile, threading

from hw_ai_probe import ai, benchmarks, chips, compare, concurrency, custom, image, run_memory, screen, sentinel, video, vram
from hw_ai_probe.console import Error
from hw_ai_probe.inventory import backends, common

COLUMNS = ('id', 'type', 'name', 'memory_mb', 'backends')
DEVICE_FIELDS = {
    'id': 'type.number; within a type, more dedicated memory first (gpu.0 is the dedicated one)',
    'type': 'cpu, gpu, npu or unknown (in disks: ssd, hdd or unknown; in memory modules: DDR4, DDR5…)', 'identified': 'true when the operating system said what the device is (false: raw has what it said)',
    'vendor': 'manufacturer as reported', 'name': 'commercial name (in audio: the sound device)', 'model': 'model or hardware id (pci:<vendor>:<device> for PCI)',
    'driver_version': 'driver version', 'firmware_version': 'firmware version, when known', 'memory_mb': 'dedicated memory in MB (null if unknown); in memory: the system RAM; in modules: the size of the module',
    'shared_memory': 'true when a GPU or NPU uses system memory instead of memory of its own (false for the CPU)',
    'max_pcie_generation': 'the highest PCIe generation of its link (4 = PCIe 4.0); null for chips inside the processor (no PCIe link)',
    'max_pcie_lane_count': 'the most PCIe lanes the chip supports (16 = x16); the board may wire fewer, which only pcie_lane_count '
                           'in get usage shows (under load); the lanes decide how fast a model loads and how offload suffers', 'instructions': 'instruction sets (cpu) or architecture tags',
    'precisions': 'numeric precisions it computes in (fp32, fp16, bf16, int8…)',
    'backends': 'ways to run AI on it: [{name, index | device}] (cuda, openvino, directml, vulkan, rocm, metal…); empty: none installed',
    'hint': 'what to install when an accelerator has no backend, or what gives it TOPS and a score when its only backends measure no compute (vulkan: bandwidth only); in warnings: what to do about that source', 'raw': 'what the system reported, untouched',
    'index': 'inside backends: the number of the device in that runtime (cuda:0 → 0)',
    'device': 'inside backends: the name of the device in that runtime (openvino:GPU.0 → GPU.0)',
    'warnings': 'scan devices: the system sources that failed or came back empty ({source, problem, hint}); get devices prints them to stderr',
    'source': 'in warnings: the system source that failed (a command, a file or an API)', 'problem': 'in warnings: what went wrong with it',
    'schema': 'scan devices: the inventory format (hw-ai-probe/inventory/v3)', 'os': 'scan devices: {system, release, machine}',
    'system': 'in os: Windows, Linux or Darwin', 'release': 'in os: the version of the system (the kernel on Linux)',
    'machine': 'in os: the processor architecture (AMD64, x86_64, arm64…)', 'devices': 'scan devices: the devices, each as in get devices',
    'memory': 'scan devices: the system RAM {memory_mb, modules}', 'modules': 'in memory: each memory module {memory_mb, speed_mhz, type}',
    'speed_mhz': 'in modules: the speed of the module in MHz (the data rate in MT/s, as the firmware reports it)',
    'disks': 'scan devices: each physical disk {model, size_gb, type, bus}', 'size_gb': 'in disks: the size in GB (10^9 bytes)',
    'bus': 'in disks: how it is connected (nvme, sata, usb, mmc, virtio…; unknown if the system does not say)',
    'audio': 'scan devices: each sound device {name, vendor}',
    'file': 'scan devices --file: the file written', 'device_count': 'scan devices --file: how many devices it holds'}
MEASURE_FIELDS = {'benchmark': 'ai, concurrency, custom, disk, image, memory, video or vram', 'device': 'what was measured: memory, disk, or the chip id (cpu.0, gpu.0, npu.0) in the rows of the others (custom: the chip the program was told to use; null when none was chosen)', 'result': 'the measures (each name ends with its unit)',
                 'elapsed_s': 'seconds the whole run took', 'checked': 'true when the automatic check passed (custom: the program ended well and its answer matched the expected one; ai: every measured number passed its check; a precision the chip does not run natively, such as int8, and a measure the runtime does not take, such as the TOPS with vulkan, are left out, not failed)',
                 'power_source': 'every benchmark that measures chips, and custom: ac (plugged in), battery (the measurements can be 30-60% lower) or null (unknown)',
                 'check': 'what was checked and the errors found (or why it failed)', 'folder': 'disk only: the folder used (the user folder shown as ~)',
                 'note': 'caveats about the measure (memory: a block too small to measure the RAM on this machine; disk: a read through '
                         'the system cache, or a folder held in memory; custom: a time reported by the program that does not count)',
                 # inside result: memory
                 'copy_gb_s': 'memory: copy speed (read + write of a block)', 'read_write_gb_s': 'memory: read and write speed',
                 'block_mb': 'memory: size of the block copied', 'repetition_count': 'memory: how many times the block was copied',
                 'thread_count': 'memory: threads used',
                 # inside result: disk
                 'write_mb_s': 'disk: write speed', 'read_mb_s': 'disk: read speed', 'file_mb': 'disk: size of the test file',
                 'read_mode': 'disk: unbuffered (bypassed the system cache: the disk itself) or buffered (the system refused it; see note)',
                 # ai: the reference and the machine
                 'devices': 'ai: one row per chip (the columns above)', 'compute_tops': 'ai, reference: the TOPS of the reference '
                 'machine that scores 1000', 'best_score': 'ai, machine: the best chip score', 'best_device': 'ai, machine: the chip with '
                 'the best score', 'total_score': 'ai, machine: the sum of the best score of each memory domain (independent jobs in '
                 'parallel, not one model split across chips)', 'total_int8_tops': 'ai, machine: measured int8 TOPS summed over the chips',
                 'total_fp16_tops': 'ai, machine: measured fp16 TOPS summed over the chips', 'declared_total_int8_tops': 'ai, machine: '
                 'declared int8 TOPS summed over the chips', 'declared_total_fp16_tops': 'ai, machine: declared fp16 TOPS summed over the chips'}
BENCHMARKS = ('ai', 'concurrency', 'custom', 'disk', 'image', 'memory', 'video', 'vram')
BENCHMARK_OPTIONS = {'ai': ('seconds', 'file', 'backend'), 'concurrency': ('copies', 'memory_mb', 'seconds', 'backend', 'file'),
                     'custom': ('input', 'expected', 'answer', 'compare', 'checker', 'min_similarity_pct', 'timeout_s', 'file'),
                     'disk': ('folder', 'size_mb', 'file'), 'image': ('seconds', 'backend', 'file'), 'memory': ('size_mb', 'file'),
                     'video': ('folder', 'seconds', 'file'), 'vram': ('backend', 'file')}   # each one's own
WITHOUT_DEVICE = ('disk', 'memory')          # they measure the machine; ai and the chip benchmarks take the ids of the chips to measure
OPTIONS_OF_ALL_BENCHMARKS = {o for opts in BENCHMARK_OPTIONS.values() for o in opts}
CAPABILITY_FIELDS = {
    'device': 'the generic id (cpu.0, gpu.0, npu.0)', 'name': 'commercial name',
    'declared_int8_tops': 'int8 tera-operations per second the chip promises (dense, no sparsity): the runtime catalogue, the driver '
                          'count (compute units × clock × rate per unit) or the CPU estimate (cores × base clock × '
                          'operations per cycle of its instruction sets)',
    'declared_fp16_tops': 'fp16 tera-operations per second the chip promises (a chip without native fp16 counts its fp32 rate)',
    'declared_memory_bandwidth_gb_s': 'memory bandwidth it promises (a discrete GPU: its memory clock × bus; CPU, integrated GPU and '
                                      'NPU: the system RAM, speed × 8 bytes per listed module)',
    'declared_source': 'where the declared numbers come from', 'memory_mb': 'memory the chip can use for AI (a discrete GPU: its '
                       'own; the CPU: the system RAM; an integrated GPU or NPU: the larger of what it reports and half the system RAM)'}
AI_FIELDS = {**CAPABILITY_FIELDS,
    'backend': 'the AI runtime that measured the chip', 'int8_tops': 'measured int8 tera-operations per second: the best checked test (matrix '
    'multiplication or convolution, each checked against a CPU reference: NumPy or PyTorch on the CPU; null when none checked)',
    'fp16_tops': 'measured fp16 tera-operations per second, the same way (see fp16_runs_as)', 'memory_bandwidth_gb_s': 'measured memory read speed (matrix × vector: what bounds an LLM generating '
    'text)', 'transfer_gb_s': 'measured copy speed from system RAM to the chip (null where the runtime does not expose it)',
    'compile_s': 'seconds to prepare (compile) the first computation on the chip', 'startup_s': 'seconds from the start of the '
    'measuring process to the first checked result (runtime load + device + compile)', 'release_s': 'seconds to release what was '
    'allocated', 'memory_released': 'true when the chip memory went back to its level before the test (null where unknown)',
    'fp16_runs_as': 'the precision the runtime really used for the fp16 tests (fp16, or fp32 on a chip without native fp16: a CPU, an '
                    'old GPU)',
    'int8_runs_as': 'the precision the runtime really used for the best int8 test, read from the compiled model (int8; fp16/fp32 = emulated, '
                    'not counted; null = the runtime does not report it, e.g. an NPU or DirectML)',
    'runs_as': 'one test: the precision it really ran in, read from the compiled model or the model it ran (null when the runtime does '
               'not report it or the test did not run)',
    'precision': 'one test: fp16 or int8',
    'score': 'the chip score: 1000 × cube root of (compute/10 TOPS × bandwidth/100 GB/s × memory axis); the memory axis is memory/8 GB '
             'up to 8 GB and then 1 point each time it doubles (16 GB = 2, 32 GB = 3, 64 GB = 4, 128 GB = 5); compute is the geometric '
             'mean of the checked int8 and fp16; no ceiling (older chips below 1000, newer above); null without measures',
    'checked': 'true when every measured number passed its check', 'check': 'what was checked and the errors found',
    'problem': 'why the chip was not measured', 'hint': 'what to do about it; on a chip measured, because --backend asked, by a runtime made for other chips: that the numbers do not '
                                                          'represent it; on a chip measured by a runtime that measures no compute '
                                                        '(vulkan: bandwidth only), what gives it TOPS and a score',
    'peak_temperature_c': 'the hottest reading of the sensor of the chip itself while it was measured; null when the library does not read '
                          'its sensor (today, the cards a runtime plugin reads usage from) or the chip has none: an integrated GPU '
                          'shares the CPU die, see peak_cpu_temperature_c',
    'peak_cpu_temperature_c': 'the hottest CPU reading while this chip was measured (the CPU drives every test and shares the die '
                              'with an integrated GPU or NPU); a chip near its limit slows its clock and measures less. Linux: the CPU '
                              'sensor; Windows: the hottest ACPI thermal zone, which may not be the die itself',
    'power_profile': 'the power profile the clocks followed (Windows: the power plan, balanced, high_performance, power_saver, '
                     'ultimate_performance or custom, without the power mode slider of Windows 11, which is not read; Linux: as '
                     'the system names it); on a laptop it moves the numbers more than the operating system does; null when unknown',
    'power_profile_source': 'where power_profile was read: power_plan (Windows), platform_profile (the firmware profile), '
                            'energy_performance_preference (the CPU preference) or cpufreq_governor',
    'screen_state': 'the screen at the start and at the end of the measurement: on, off, changed (one at the start, another at the end) or none (no screen is '
                    'connected, as in a server); null when the system does not say, and always on macOS. With the screen off a laptop may measure lower',
    'reference': 'the fixed chip worth 1000 points (changing it is a new contract version)',
    'tests': 'every test of every runtime of every chip: device, backend, test (the shape: square matmul, LLM-prefill matmul, 3×3 '
             'convolution), precision, throughput_tops, error_pct (relative error against the CPU, in %) and checked; a chip keeps its '
             'best checked test per precision, and the fully checked runtime with the best score',
    'throughput_tops': 'tera-operations per second of one test (throughput: requests one after another, as fast as the runtime '
                       'takes them; some runtimes queue several at once)',
    'bandwidth_gb_s': 'one bandwidth test (matrix × vector of one size): GB/s read; the chip keeps the best size above twice its cache',
    'latency_ms': 'one request alone, waiting for its result (median), in milliseconds: what real-time voice and the first token of an '
                  'LLM feel; null when the test did not check', 'error_pct': 'relative error of one test against the CPU reference, in % (null when the result was not finite)',
    'test': 'the shape of one test',
    **{ai.llm_key(b): f'the ceiling of tokens per second for a {b:g}-billion-parameter LLM in int4 on this chip: the best checked '
                      f'bandwidth of the chosen runtime (the higher of memory_bandwidth_gb_s and any checked int4 decode test, so it '
                      f'can exceed memory_bandwidth_gb_s ÷ weights) ÷ the weights ({b:g} × 0.5 byte × 1.1 = {b * 0.55:g} GB); one user at a '
                      'time, the whole model in this chip memory; real programs reach about 60–85% of it; the prompt reading (prefill) is '
                      f'not included; null when the model does not fit in the chip memory or the chip has no checked bandwidth. Each chip '
                      f'has only its band of {ai.LLM_BAND_SIZE} sizes of the ladder (0.5B to 671B): the largest that fit its memory, or the '
                      'smallest when fewer fit; the table adds a column for each size some chip has' for b in ai.LLM_SIZES_BILLIONS}, 'machine': 'best_score and best_device (what one job alone reaches), total_score (the sum of the chips: how much runs in '
               'parallel; integrated GPU, NPU and CPU share the system RAM), total_int8_tops and total_fp16_tops (the measured TOPS of '
               'the chips added up) and declared_total_int8_tops / declared_total_fp16_tops (the same for the declared)'}
CHIP_FIELDS = {
    # concurrency
    'max_copy_count': 'concurrency: the most copies of the job that ran together with every result right (check says what happened next: '
                      'an error, the RAM, or the number of --copies)',
    'useful_copy_count': 'concurrency: the fewest copies that reach 90% of the best throughput: past it, more jobs only share the same speed',
    'single_throughput_tops': 'concurrency: the throughput of one copy alone', 'best_throughput_tops': 'concurrency: the best throughput '
    'of all the copies added up', 'copy_memory_mb': 'concurrency: the memory one copy takes, with what its runtime keeps (the memory of the '
    'chip, or the system RAM on a chip that shares it); null where the library cannot read it',
    'copy_count': 'concurrency, one test: how many copies ran together, each in its own process', 'slowest_copy_tops': 'concurrency, one '
    'test: the throughput of the copy that got the least of the chip', 'fastest_copy_tops': 'concurrency, one test: the throughput of the '
    'copy that got the most (far from slowest_copy_tops: the chip is not divided evenly)', 'longest_run_ms': 'concurrency, one test: the '
    'longest a single run took in any copy, waiting for its turn included', 'memory_used_mb': 'concurrency, one test: the memory all the '
    'copies took together',
    # vram
    'free_memory_mb': 'vram: the memory of the card that was free when the measure started', 'usable_memory_mb': 'vram: how much was kept on '
    'the card with all of it still read at full speed', 'limited_by': 'vram: what ended it: spill (the system moved part of it to the RAM), '
    'refused (the card gave no more), size (everything the card declares was used), time, or wrong data', 'spill_bandwidth_gb_s': 'vram: the '
    'read speed once part of it left the card (null when it never did)', 'held_memory_mb': 'vram, one test: how much was kept on the card',
    # image
    'image_fps': 'image: 1080p frames per second, each one going from the RAM to the chip and back (in the row of the chip: all the effects in a row)',
    # video
    'codec': 'video, one test: h264, hevc or av1', 'encoder': 'video, one test: the ffmpeg encoder used', 'encode_fps': 'video, one test: 1080p '
    'frames compressed per second (null when the encoder does not exist here or its clip did not pass)', 'decode_fps': 'video, one test: 1080p '
    'frames read per second and brought to the RAM (null when the chip does not decode this codec)', 'ssim_pct': 'video, one test: how close the '
    'encoded clip is to the source (structural similarity, 100 = identical), at the same bitrate for every encoder',
    **{f'{c}_{way}_fps': f'video: 1080p frames {done} per second in {c} by the video engine of the chip; null when it does not do it'
       for c in video.CODECS for way, done in (('encode', 'compressed'), ('decode', 'read'))}}
CUSTOM_FIELDS = {
    'status': 'custom: ok (the program ended with code 0; checked says whether the answer matched) or error',
    'exit_code': f'custom: the exit code of the program ({sentinel.TIMEOUT_EXIT_CODE}: stopped at the time limit; 128 + N: ended by signal N)',
    'error_class': 'custom: out_of_memory, timeout, device_lost, device_error, missing_file, interrupted or nonzero_exit; null when it ended well',
    'run_s': 'custom: seconds from the start of the program to its end, with everything it loads (elapsed_s also has the comparison and the readings)',
    'reported_work_s': 'custom: seconds of the work alone, without loading the model, as the program itself wrote them in the file named by '
                       f'{custom.WORK_TIME_VARIABLE}; the library only checks that they fit in run_s; null when the program wrote none (or see note)',
    'process_memory_mb': 'custom: the most RAM the program and its children used together, read every '
                         f'{run_memory.MEMORY_EVERY_S:g} s (memory they share counts once for each; null on macOS)',
    'device_memory_mb': 'custom: how much more memory of the chosen chip (its own plus the shared) was in use at the peak than before the '
                        'program started; another program on the chip counts too; null without a chosen chip or where it is not read',
    'similarity_pct': 'custom: how close the answer is to the expected one, rounded down (null with compare exact, or when nothing was compared)',
    'compare': 'custom: how the answer was compared: exact (the bytes), text (the characters, any spacing), words (the words in order, without case '
               'or punctuation: 100 minus the word error rate) or checker (a program of the caller)',
    'min_similarity_pct': 'custom: the similarity asked for (100 when not given; null with compare exact)',
    'usage': 'custom: one row per device (the RAM, the CPU, each GPU and NPU) with what get usage read while the program ran, by any program; a chosen chip that '
             'stayed idle was not used by the program', 'sample_count': 'custom: how many usage readings were taken (one about every '
    f'{run_memory.USAGE_EVERY_S:g} s; with few, the peaks may have been missed)',
    'mean_utilization_pct': 'usage: the mean % in use', 'peak_utilization_pct': 'usage: the highest % in use',
    'memory_used_before_mb': 'usage: memory in use just before the program started', 'peak_memory_used_mb': 'usage: the most memory in use',
    'shared_memory_used_before_mb': 'usage: system memory the GPU/NPU was using before', 'peak_shared_memory_used_mb': 'usage: the most system memory the GPU/NPU used',
    'peak_clock_mhz': 'usage: the highest clock', 'pcie_generation': 'usage: the highest PCIe generation of the link meanwhile',
    'pcie_lane_count': 'usage: the most PCIe lanes in use meanwhile'}
AI_COLUMNS = {'devices': lambda rows: ('device', 'name', 'backend', 'int8_tops', 'fp16_tops', 'memory_bandwidth_gb_s', 'memory_mb',
                                       *ai.llm_columns(rows), 'score', 'peak_temperature_c', 'peak_cpu_temperature_c', 'checked', 'problem', 'hint'),
              'tests': ('device', 'backend', 'test', 'precision', 'runs_as', 'throughput_tops', 'bandwidth_gb_s', 'latency_ms', 'error_pct',
                        'checked')}


def _device_columns(rows):
    """the columns of the chips: those of the AI score, or every field of the other benchmarks but the long check"""
    return AI_COLUMNS['devices'](rows) if 'score' in rows[0] else tuple(k for k in rows[0] if k != 'check')


def _test_columns(rows): return AI_COLUMNS['tests'] if 'precision' in rows[0] else tuple(rows[0])


BENCHMARK_COLUMNS = {'devices': _device_columns, 'tests': _test_columns}


def _whole(options, name, what):
    """the whole number above zero of an option (None without it); what: how the hint names it, ending in an example"""
    v = options.get(name); flag = f'--{name.replace("_", "-")}'
    if v is None: return None
    if v is True or v == '': raise Error(f'missing value for {flag}', f'use {what}')
    if not str(v).isdigit() or int(v) < 1: raise Error(f'invalid {flag}: {v}', f'use {what}')
    return int(v)


def _folder(options):
    """the folder of --folder as the program uses it, or None without one (_path(None) is '<cwd>/None')"""
    folder = options.get('folder'); return None if folder in (None, True, '') else _path(folder)


def _size(options): return _whole(options, 'size_mb', 'a whole number of megabytes, e.g. --size-mb 128')


def _text_option(options, name, example):
    """the text of an option (None without it); the option without a value is an error"""
    v = options.get(name)
    if v is True or v == '': raise Error(f'missing value for --{name.replace("_", "-")}', f'use --{name.replace("_", "-")} {example}')
    return v


def _number_option(options, name, example):
    v = _text_option(options, name, example)
    if v is None: return None
    try: return float(v)
    except ValueError: raise Error(f'invalid --{name.replace("_", "-")}: {v}', f'use a number: --{name.replace("_", "-")} {example}') from None


def _split_command(text, windows=os.name == 'nt'):
    """a command written in one option, as a list; quotes keep a path with spaces together (on Windows, a backslash is part of the path)"""
    words = shlex.shlex(text, posix=True, punctuation_chars=False); words.whitespace_split, words.commenters = True, ''
    if windows: words.escape = ''
    try: return list(words)
    except ValueError as e: raise Error(f'could not read the command {text}: {e}', 'close the quotes around each path with spaces') from None


@contextlib.contextmanager
def _ending_on_signals():
    """while the block runs, a request to end this process (SIGTERM, a closed terminal) leaves through the finally blocks, which end the
    program it runs; without it the program, in a session of its own, would go on. On Windows a killed process gets no notice"""
    def leave(number, frame): raise SystemExit(128 + number)
    names = [getattr(signal, n) for n in ('SIGTERM', 'SIGHUP') if hasattr(signal, n)] if threading.current_thread() is threading.main_thread() else []
    before = {n: signal.signal(n, leave) for n in names}
    try: yield
    finally:
        for n, handler in before.items(): signal.signal(n, handler)


def register(con, collect):
    def find(names, inv=None):
        inv = inv or collect(); devs = inv['devices']
        for w in inv.get('warnings') or []: _warn(w)    # an incomplete snapshot warns on stderr (the JSON does not change)
        if not names: return devs
        missing_ids = [n for n in names if n not in {d['id'] for d in devs}]
        if missing_ids: raise Error(f'unknown device: {missing_ids[0]}', f'list the ids with: {con.name} get devices')
        return [d for d in devs if d['id'] in names]

    @con.command('get', 'devices', 'list the devices (cpu, gpu, npu…) with their backends', aliases=('device',), columns=COLUMNS, fields=DEVICE_FIELDS, options=())
    def _get(names, options, rest): return find(names)

    @con.command('describe', 'device', 'everything about one device', fields=DEVICE_FIELDS, options=())
    def _describe(names, options, rest):
        if not names: raise Error('missing device id', f'list the ids with: {con.name} get devices')
        if len(names) > 1:                                              # a second id is not dropped in silence
            raise Error(f'describe device takes one id, got {len(names)}: {" ".join(names)}',
                        f'describe them one at a time, or see them all with: {con.name} get devices {" ".join(names)} -o wide')
        return find(names)[0]

    @con.command('scan', 'devices', 'take the inventory now; --file <file.json> writes it there (without it, only shows)', fields=DEVICE_FIELDS, options=('file',))
    def _scan(names, options, rest):
        target = _file(options); inv = collect()
        if target is None: return inv
        _write_json(target, inv)
        return {'file': common.sanitize(os.path.abspath(target)), 'device_count': len(inv['devices'])}

    def _ai(names, options):
        from hw_ai_probe import ai
        seconds = _seconds(options, ai.SECONDS_PER_MEASURE); target = _file(options)     # option errors before measuring
        runtimes = _backends(options, sorted(ai.plugin_meters()))
        inv = collect(); ids = [d['id'] for d in find(names, inv)] if names else None
        if runtimes: _measured_by(inv, ids, runtimes, ai)                                    # before measuring, as the other errors
        r = ai.measure(inv, common.Ctx(), ids, seconds=seconds, backends=runtimes)
        return _finish(r, target)

    def _on_chips(name, names, options):
        """concurrency, image, video and vram: the option errors first, then the chips"""
        seconds = _seconds(options, None); target = _file(options)
        copies = _whole(options, 'copies', 'how many copies to try, e.g. --copies 4')
        memory_mb = _whole(options, 'memory_mb', 'the megabytes each copy keeps in use, e.g. --memory-mb 2000')
        job = {'concurrency': 'load', 'image': 'image', 'vram': 'vram'}.get(name)
        extra = {'backends': _backends(options, sorted(chips.job_plugins(job)))} if job else {}
        extra.update({k: v for k, v in (('seconds', seconds), ('copies', copies), ('memory_mb', memory_mb)) if v is not None})
        if name == 'video': extra['folder'] = _folder(options)
        inv = collect(); ids = [d['id'] for d in find(names, inv)] if names else None
        r = {'concurrency': concurrency, 'image': image, 'video': video, 'vram': vram}[name].measure(inv, common.Ctx(), ids, **extra)
        return _finish(r, target)

    def _finish(r, target):
        if r.get('power_source') == 'battery':
            _warn({'source': 'power', 'problem': 'the machine is on battery: the measurements can be 30-60% lower',
                     'hint': 'plug it in to compare with other runs'})
        return _measured(r, target)

    def _measured(r, target):
        """what every benchmark does with its result: the warning of the screen (ADR-0031) and the file"""
        if r.get('screen_state') in screen.WARNED:
            _warn({'source': 'screen', 'problem': 'the screen was off during all or part of the measurement: it may not compare with one made with the screen on',
                     'hint': 'keep the screen on and measure again'})
        if target: _write_json(target, r)
        return r

    def _custom(names, options, command):
        if len(names) > 1: raise Error(f'run benchmark custom takes one device, got {len(names)}: {" ".join(names)}', 'run it once for each chip')
        if not command: raise Error('missing command: the program to run', f'usage: {con.name} run benchmark custom [device] --expected <file> [--input <file>] -- <program> [arguments]')
        path = lambda name: (lambda v: _path(v) if v is not None else None)(_text_option(options, name, '<file>'))
        checker, minimum = _text_option(options, 'checker', '"python compare.py"'), _number_option(options, 'min_similarity_pct', '90')
        timeout_s = _number_option(options, 'timeout_s', '600')
        call = {'expected': path('expected'), 'input': path('input'), 'answer': path('answer'), 'compare': _text_option(options, 'compare', '|'.join(compare.METHODS)),
                'checker': _split_command(checker) if checker else None, 'min_similarity_pct': minimum, **({} if timeout_s is None else {'timeout_s': timeout_s})}
        if not call['expected']: raise Error('missing --expected', 'pass the file with the right answer: --expected <file>')
        target = _file(options)
        for name in ('expected', 'input', 'answer'):
            if target and call[name] and custom.same_file(target, call[name]):
                raise Error(f'--file and --{name} are the same file: the result would overwrite it', 'choose another file for --file')
        inv = collect(); device = find(names, inv)[0]['id'] if names else None
        with _ending_on_signals(): r = custom.measure(inv, command, device=device, **call)
        return _measured(r, target)

    @con.command('get', 'capability', 'the declared AI capability of each chip: int8 and fp16 TOPS, memory bandwidth, memory for AI '
                 '(fast: nothing runs on the chips)', aliases=('capabilities',),
                 columns=('device', 'name', 'declared_int8_tops', 'declared_fp16_tops', 'declared_memory_bandwidth_gb_s', 'memory_mb'),
                 fields=CAPABILITY_FIELDS, options=())
    def _capability(names, options, rest):
        from hw_ai_probe import ai
        inv = collect(); ids = {d['id'] for d in find(names, inv)}
        return [x for x in ai.declared(inv, ctx=common.Ctx()) if x['device'] in ids]

    @con.command('run', 'benchmark', 'quick benchmark: memory [--size-mb N] | disk --folder <folder> [--size-mb N] | '
                 'concurrency [device...] [--copies N] [--memory-mb N kept by each] [--seconds N per level] [--backend <runtime>] (how many jobs '
                 'fit together on a chip and how it is divided) | vram [device...] [--backend <runtime>] (the memory a card really gives) | '
                 'image [device...] [--seconds N per effect] [--backend <runtime>] (effects without AI) | video --folder <folder> [device...] [--seconds N '
                 'per test] (H.264, HEVC and AV1 with ffmpeg, whose test clip of about 200 MB stays in the folder only during the measure) | '
                 'custom [device] --expected <file> '
                 '[--input <file>] [--answer <file>] [--compare exact|text|words or --checker "<command>"] [--min-similarity-pct N] [--timeout-s N] -- <program> '
                 '[arguments] (runs your program once, e.g. a real model, and checks its answer, where {input}, {answer}, {device} and {<backend>} in its '
                 'arguments become the files, the chip id and the name of the chip in that runtime) | ai [device...] '
                 '[--backend <runtime[,runtime]>: measure with those only] [--seconds N per test] (TOPS, bandwidth and the AI score of each '
                 'chip and the machine; heavy: it warms every chip, so run it when the GPU is idle); --file <f.json> writes the result; '
                 'always self-checked', columns=BENCHMARK_COLUMNS, fields={**CHIP_FIELDS, **CUSTOM_FIELDS, **AI_FIELDS, **MEASURE_FIELDS}, options=tuple(sorted(OPTIONS_OF_ALL_BENCHMARKS)),
                 names=BENCHMARKS, options_by_name=BENCHMARK_OPTIONS, takes_command=True)
    def _run(names, options, rest):
        if not names or names[0] not in BENCHMARKS:
            raise Error(f'unknown benchmark: {names[0]}' if names else 'missing benchmark name', f'available: {", ".join(BENCHMARKS)}')
        other = [o for o in options if o in OPTIONS_OF_ALL_BENCHMARKS and o not in BENCHMARK_OPTIONS[names[0]]]
        if other:                                                       # an option of another benchmark is not ignored in silence
            raise Error(f'--{other[0].replace("_", "-")} does not apply to run benchmark {names[0]}',
                        f'run benchmark {names[0]} accepts: ' + ', '.join(f'--{o.replace("_", "-")}' for o in BENCHMARK_OPTIONS[names[0]]))
        if names[0] == 'custom': return _custom(names[1:], options, rest)
        if rest: raise Error(f'unexpected command after --: {" ".join(rest)}', f'run benchmark {names[0]} takes no command; run benchmark custom runs one')
        if names[0] == 'ai': return _ai(names[1:], options)
        if names[0] not in WITHOUT_DEVICE: return _on_chips(names[0], names[1:], options)
        if names[1:]:                                                  # these measure the machine: a device here is a mistake
            raise Error(f'run benchmark {names[0]} takes no device: {names[1]}', 'to measure a chip: run benchmark ai <device>')
        size_mb = _size(options); target = _file(options)
        if names[0] == 'memory': r = benchmarks.memory(**({'size_mb': size_mb} if size_mb else {}))
        else:
            r = benchmarks.disk(_folder(options), **({'size_mb': size_mb} if size_mb else {}))
        return _measured(r, target)


def warning_line(w):
    """one line, even when the text (of an exception, for example) has several"""
    return ' | '.join(l.strip() for l in f"warning: {w['source']}: {str(w['problem']).strip()} (hint: {w['hint']})".splitlines() if l.strip())


def read_warning(line):
    """the {'source', 'problem', 'hint'} of a warning_line, or None when the line is not one"""
    m = re.fullmatch(r'warning: (.+?): (.*?) \(hint: (.*)\)', line)
    return m and {'source': m[1], 'problem': m[2], 'hint': None if m[3] == 'None' else m[3]}


def _warn(w):
    """a system-source warning on stderr: 'warning: source: problem (hint: what to do)'; the JSON of the output does not change"""
    print(warning_line(w), file=sys.stderr)


def read_skill():
    """the agent skill shipped in the package (hw_ai_probe/agent_skill.md; plugins/hw-ai-probe/skills/hw-ai-probe/SKILL.md in the repository is the same file)"""
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'agent_skill.md'), encoding='utf-8') as f: return f.read()


def _path(v):
    """a path given on the command line, as the program uses and saves it: ~ expanded (the tool shows the user folder as ~, and
    the shell does not expand it inside quotes) and absolute (a saved relative path would only work from that folder)"""
    return os.path.abspath(os.path.expanduser(str(v)))


def _file(options):
    """the --file path (None without the option), already tried (_writable); --file without a path is an error (it is not silently
    ignored)"""
    target = options.get('file')
    if target is True or target == '': raise Error('missing file after --file', 'use --file <file.json>')
    return _writable(_path(target)) if target else target


def _cannot_write(target, e):
    return Error(f'could not write {os.path.abspath(target)}: {e.strerror or e}', 'choose a writable path for --file')


def _writable(target):
    """tries the --file path before the work: a benchmark that could only write at the end lost the whole measure. Creates any
    missing folder (as the writing does) and a scratch file beside the target, removed at once; the target is not created yet"""
    folder = os.path.dirname(target)
    try:
        os.makedirs(folder, exist_ok=True)
        if os.path.isdir(target): raise IsADirectoryError(errno.EISDIR, os.strerror(errno.EISDIR))
        if os.path.exists(target) and not os.access(target, os.W_OK): raise PermissionError(errno.EACCES, os.strerror(errno.EACCES))
        fd, scratch = tempfile.mkstemp(prefix='.hw-ai-probe-', dir=folder); os.close(fd); os.remove(scratch)
    except OSError as e: raise _cannot_write(target, e) from None
    return target


def _measured_by(inv, ids, runtimes, ai):
    """with --backend: each chip asked for by name is measured by one of those runtimes, and without names some chip of the machine
    is; otherwise an error before measuring (the chip used to vanish from the result, with exit 0 and no reason)"""
    chips = [d for d in inv.get('devices') or [] if d['type'] in ai.AI_TYPES and (not ids or d['id'] in ids)]
    known = set(ai.plugin_meters())
    names = lambda d, asked: sorted({b['name'] for b in backends.usable(d, asked=asked) if b['name'] in known})
    own = lambda d: names(d, runtimes) or names(d, known)             # one not made for the chip counts when asked, or as the only one
    asked = ', '.join(runtimes)
    if ids:
        for d in chips:
            if not set(own(d)) & set(runtimes):
                raise Error(f"{d['id']} is not measured by {asked}",
                            f"measure it with: --backend {','.join(own(d))}" if own(d) else 'no AI runtime of this library measures it')
    elif not any(set(own(d)) & set(runtimes) for d in chips):
        others = sorted({b for d in chips for b in own(d)})
        raise Error(f'no device of this machine is measured by {asked}',
                    f"the runtimes that measure them: {', '.join(others)}" if others else 'no AI runtime of this library measures them')


def _write_file(target, text):
    """writes the text where --file asked, creating any missing folder (the same for every command with --file)"""
    try:
        os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
        with open(target, 'w', encoding='utf-8', newline='\n') as f: f.write(text)
    except OSError as e: raise _cannot_write(target, e) from None


def _write_json(target, data):
    _write_file(target, json.dumps(data, ensure_ascii=False, indent=1, default=str))


def _backends(options, known):
    """--backend cuda[,openvino]: only these runtimes measure (None = all of them); a name outside 'known' is an error"""
    v = options.get('backend')
    if v is None: return None
    names = [x.strip() for x in ('' if v is True else str(v)).split(',') if x.strip()]
    if not names: raise Error('missing value for --backend', f'use one or more of: {", ".join(known)} (comma-separated)')
    wrong = [x for x in names if x not in known]
    if wrong: raise Error(f'unknown backend: {wrong[0]}', f'use one or more of: {", ".join(known)} (comma-separated)')
    return names


def _seconds(options, default):
    v = options.get('seconds')
    if v is None: return default
    if v is True or v == '': raise Error('missing value for --seconds', 'use a positive number of seconds per test, e.g. --seconds 2')
    try: s = float(v)
    except (TypeError, ValueError): s = 0
    if s <= 0: raise Error(f'invalid --seconds: {v}', 'use a positive number of seconds per test, e.g. --seconds 2')
    return s


# ---------------- sentinel: runs, health and the auditable log ----------------
RUN_FIELDS = {'run': 'the id of the run, chosen by the program that starts it and written in every event; two runs with the same id in a log are shown as one', 'status': 'ok, error, running, stalled or lost (stalled: no heartbeat for more than heartbeat_max_s, or running for more than '
                        f'{sentinel.SLOW_FACTOR:g} times expected_s; lost: its process is gone without an end event; in logs run, only the end '
                        'event has it: ok)', 'task': 'what kind of job', 'device': 'where it ran',
                   'started_at': 'start time (ISO 8601 UTC)', 'elapsed_s': 'seconds so far, or in total (in logs run: since the start, at that event)', 'expected_s': 'seconds it was expected to take',
                   'error_class': 'out_of_memory, timeout, device_lost, device_error, missing_file, interrupted, nonzero_exit or unknown',
                   'problem': 'why it is stalled or lost, or the end of the error message (a command that exited non-zero: '
                              '"exit code N", then the end of its output)',
                   'peak_temperatures': 'the hottest reading of each device during the run, [{device, temperature_c}]; only when the '
                                        'program that runs it gave the sentinel its sensors (e.g. sensors=lambda: '
                                        'usage.temperatures(inventory=inv))',
                   'process_memory_mb': 'the most RAM the program of the run and its children used together (in logs run: until that event); a run inside a '
                                        'program (sentinel.Run) counts the whole program; only when the run was given memory=run_memory.watcher(inventory), '
                                        'and never on macOS',
                   'device_memory_mb': 'how much more memory of the device of the run (its own plus the shared) was in use at the peak than before the run (in '
                                       'logs run: until that event); another program on that device counts too; only with memory, as above, and where the '
                                       'memory of the device is read',
                   'temperature_c': 'the temperature of one device, in degrees Celsius'}
HEALTH_FIELDS = {'log': 'the log read', 'run_count': 'runs in the log', 'ok_count': 'finished well', 'error_count': 'finished with an error',
                'running_count': 'running and alive', 'stalled_count': 'no heartbeat for too long, or far beyond the expected time', 'lost_count': 'its process is gone without an end event',
                'healthy': 'true when nothing is stalled or failed', 'problems': 'the stalled and failed runs, each with the fields below',
                **RUN_FIELDS}
EVENT_FIELDS = {'event_at': 'time of the event (ISO 8601 UTC)', 'run': 'the run', 'event': 'start, heartbeat, end or error', 'elapsed_s': 'seconds since start',
                 'message': 'heartbeat text or error message', 'error_class': RUN_FIELDS['error_class'], 'exit_code': 'exit code of a command',
                 'status': 'end event only: ok (the run finished without error)',
                 'pid': 'start and process events: the process id being watched',
                 'pid_started_at': 'start and process events: when that process started (ISO 8601 UTC), so a reused pid is not mistaken for it',
                 'heartbeat_max_s': 'start event: seconds without a heartbeat before the run counts as stalled',
                 'temperatures': 'start, end, error and some heartbeats (at most one reading every sensors_every_s): the temperature of '
                                 'each device with a sensor, [{device, temperature_c}]; only when the run was given sensors',
                 'process_memory_mb': RUN_FIELDS['process_memory_mb'], 'device_memory_mb': RUN_FIELDS['device_memory_mb'],
                 'temperature_c': RUN_FIELDS['temperature_c']}


def _log(options, must_exist=True):
    """the --log path; it must exist unless the command waits for it (logs run --follow)"""
    v = options.get('log')
    if not v or v is True: raise Error('missing --log', 'point to the JSONL log of the runs: --log <file.jsonl> (the program that uses the library knows where its own is)')
    if must_exist and not os.path.isfile(_path(v)):
        raise Error(f'log not found: {v}', 'check the path given to --log: the log is the file the runs write (sentinel.Run or watch_process)')
    return _path(v)


PROCESSES_SHOWN = 10
PROCESS_FIELDS = {
    'name': 'the name of the executable, without its folder or arguments (Linux: up to 15 characters); null when the system gives none',
    'pid': 'the process id', 'commit_used_mb': 'what the system promised to it, used or not: what counts against commit_available_mb of get usage, and '
    'what closing it gives back; null on Linux, where the kernel does not say it',
    'peak_commit_used_mb': 'the most commit it has had since it started; null on Linux', 'memory_used_mb': 'the RAM it is using, with the pages it '
    'shares with others (adding up processes counts them more than once)', 'peak_memory_used_mb': 'the most RAM it has used since it started'}

DEVICE_PROCESS_FIELDS = {
    'device': 'the generic id of the chip (gpu.0, npu.0…), as in get usage; null when the system does not say which one it is',
    'pid': 'the process id; a program in two chips has a row for each', 'name': PROCESS_FIELDS['name'],
    'utilization_pct': 'the busiest engine of the chip for this program; 0: it has the chip open and idle; null: unknown (always off Windows, and on '
                       'a card with a load that the Windows counters do not see, as may happen with CUDA: get usage has the % of the whole card)',
    'memory_used_mb': 'dedicated memory it uses in the chip; null when unknown. Programs share some of it: adding them up can pass the total of get usage',
    'shared_memory_used_mb': 'system memory it uses through the chip (all of it, in an integrated GPU or an NPU); null when unknown'}


def register_usage(con, collect=None):
    """the usage now (RAM, each GPU and NPU) — hw_ai_probe.usage"""
    @con.command('get', 'usage', 'what is in use now: system memory, the CPU, and each GPU and NPU (busiest engine %, memory in use, '
                 'temperature, clock)',
                 columns=('device', 'name', 'utilization_pct', 'memory_used_mb', 'shared_memory_used_mb', 'memory_mb', 'commit_available_mb', 'temperature_c', 'clock_mhz'),
                 fields={'device': 'memory, cpu.0, or the generic id (gpu.0, npu.0…)', 'name': 'commercial name (system memory for the memory row)',
                         'utilization_pct': 'memory: % in use; cpu: % utility on Windows, busy share of /proc/stat on Linux; gpu/npu: the busiest engine',
                         'memory_used_mb': 'memory in use (dedicated, for a GPU)', 'shared_memory_used_mb': 'system memory the GPU/NPU is using',
                         'memory_mb': 'memory the programs can use: the system RAM in the memory row; the dedicated memory of a discrete GPU as the '
                                      'system reports it now (on Windows it can be below memory_mb in get devices, which is the physical size); free '
                                      'now = memory_mb - memory_used_mb; null for the CPU, an integrated GPU or an NPU (they use the system memory)',
                         'temperature_c': 'degrees Celsius now (cpu: the hottest ACPI thermal zone on Windows, which may be near the CPU rather '
                                          'than in it; the CPU sensor on Linux; gpu: its plugin); null when the system does not report it, '
                                          'or when there is no telling which of two identical cards the reading is of',
                         'pcie_generation': 'PCIe generation of the link now (drops when idle to save power; if it stays low '
                                            'under load, the card sits in a slower slot or riser)',
                         'pcie_lane_count': 'PCIe lanes of the link now',
                         'commit_available_mb': 'memory: how much the system can still promise to programs; below the free RAM, it is what stops a new '
                                                'program (it fails with RAM to spare). Windows may raise it by growing the page file. null in the other rows, on macOS and on '
                                                'Linux unless vm.overcommit_memory is 2 (elsewhere the system has no such limit)',
                         'commit_limit_mb': 'memory: the most the system can promise to all the programs together (Windows: RAM + page file); null as above',
                         'clock_mhz': 'clock now in MHz (cpu: frequency × % performance on Windows, cpufreq average on Linux; gpu: its plugin, or on Linux the clock the kernel shows in sysfs, 0 while the GPU sleeps); '
                                      'null when unknown'}, options=())
    def _usage(names, options, rest):
        from hw_ai_probe import usage
        rows = usage.read(warn=_warn)                                                     # a source that fails warns on stderr
        unread = [n for n in names if n not in {x['device'] for x in rows}]
        if unread:          # not read is not absent: only an id the inventory lacks is unknown (memory and cpu.0 always have a row)
            known = {d['id'] for d in (collect() if collect else {}).get('devices') or []}
            unknown = [n for n in unread if n not in known]
            if unknown: raise Error(f'unknown device: {unknown[0]}', f'list the ids with: {con.name} get devices')
            for n in unread: _warn({'source': 'usage', 'problem': f'no usage reading for {n}', 'hint': 'its usage source failed or is not supported here'})
        return [x for x in rows if not names or x['device'] in names]

    @con.command('get', 'processes', f'the programs that hold the most memory now, the biggest first ({PROCESSES_SHOWN} of them, or --limit <number>); with '
                 'pids, only those', aliases=('process',), fields=PROCESS_FIELDS, options=('limit',))
    def _processes(names, options, rest):
        from hw_ai_probe import processes
        limit = _whole(options, 'limit', 'how many to show, e.g. --limit 20')
        if names and limit: raise Error('--limit does not go with pids', 'give the pids, or --limit <number>')
        rows = processes.read()
        if not rows: raise Error('no process could be read', 'the memory of each process is read on Windows and on Linux (from /proc), not on macOS')
        unknown = [n for n in names if n not in {str(r['pid']) for r in rows}]
        if unknown: raise Error(f'no process with the pid {unknown[0]}', f'list them with: {con.name} get processes --limit 50')
        return [r for r in rows if str(r['pid']) in names] if names else rows[:limit or PROCESSES_SHOWN]

    @con.command('get', 'device-processes', 'the programs that use each GPU and NPU now (usage %, memory), by chip, the busiest first; with ids, only '
                 'those chips', aliases=('device-process',), fields=DEVICE_PROCESS_FIELDS, options=())
    def _device_processes(names, options, rest):
        from hw_ai_probe import device_processes
        rows = device_processes.read(warn=_warn)
        idle = [n for n in names if n not in {r['device'] for r in rows}]
        known = {d['id'] for d in (collect() if idle and collect else {}).get('devices') or [] if d['type'] in ('gpu', 'npu')}
        unknown = [n for n in idle if n not in known]
        if unknown: raise Error(f'not a GPU or NPU of this machine: {unknown[0]}', f'list the ids with: {con.name} get devices; the programs on the CPU: '
                                                                                   f'{con.name} get processes')
        return [r for r in rows if not names or r['device'] in names]


CONFIG_FIELDS = {'file': 'the configuration file', 'backend_python': 'backend → the Python that has its module',
                 'python_search': 'folders whose environments are tested for each backend module'}   # get config and both set commands


def register_config(con):
    """the library configuration (~/.hw-ai-probe/config.json, or HW_AI_PROBE_CONFIG): the Python of each backend that lives in
    another environment (backend_python) and the folders where to look for Python environments (python_search)"""
    @con.command('get', 'config', 'the library configuration: the Python of each backend and the folders searched for Python environments',
                 fields=CONFIG_FIELDS, options=())
    def _config(names, options, rest):
        return common.sanitize({'file': common.config_path(), 'backend_python': {}, 'python_search': [], **common.read_config()})

    @con.command('get', 'skill', 'the agent skill (SKILL.md) that ships with the library: it prints it; --file <path> writes it there '
                 '(e.g. into the skills folder of your agent tool)', text='content', options=('file',),
                 fields={'name': 'the skill name (front matter)', 'description': 'when an agent should use it (front matter)',
                         'content': 'the whole SKILL.md (without --file; printed as is in table mode)',
                         'file': 'with --file: where it was written (the user folder shown as ~)'})
    def _skill(names, options, rest):
        target = _file(options); content = read_skill()
        front = dict(re.findall(r'^(name|description):\s*(.+)$', content.split('---')[1], re.M)) if content.startswith('---') else {}
        head = {'name': front.get('name'), 'description': front.get('description')}
        if target is None: return {**head, 'content': content}
        _write_file(target, content)
        return {'file': common.sanitize(os.path.abspath(target)), **head}

    @con.command('set', 'backend-python', 'the Python that has a backend module (e.g. OpenVINO in its own environment): set backend-python <backend> <python>', fields=CONFIG_FIELDS, options=())
    def _backend_python(names, options, rest):
        plugins = {n: m for n, m in backends.discover() if getattr(m, 'MODULE', None)}
        modules = {n: m.MODULE for n, m in plugins.items()}
        with_module = ', '.join(sorted(modules))
        if len(names) > 2:                                              # most often a path with a space, without quotes
            raise Error(f'set backend-python takes a backend and a python, got {len(names)} words: {" ".join(names)}',
                        'put quotes around a python path that has spaces: '
                        f'{con.name} set backend-python <backend> "<python path with spaces>"')
        if len(names) != 2: raise Error('missing backend or python', f'usage: {con.name} set backend-python <backend> <python>  (backends: {with_module})')
        if names[0] not in modules: raise Error(f'unknown backend: {names[0]}', f'use one of: {with_module}')
        names = [names[0], _path(names[1])]
        if not os.path.isfile(names[1]): raise Error(f'python not found: {names[1]}', 'give the full path of python(.exe) inside the environment')
        if not common.python_has_module(names[1], modules[names[0]]):
            raise Error(f'{modules[names[0]]} is not installed in that python', getattr(plugins[names[0]], 'MEASURE_HINT', None) or
                        f'install it there (<that python> -m pip install {modules[names[0]]}), or point to the environment that has it')
        d = common.read_config(); d.setdefault('backend_python', {})[names[0]] = names[1]
        return common.sanitize({'file': common.write_config(d), **d})

    @con.command('set', 'python-search', 'folders whose Python environments are tested for each backend module: set python-search <folder> [folder...] '
                 '[--add: keep the ones already there]', fields=CONFIG_FIELDS, options=('add',))
    def _python_search(names, options, rest):
        if not names: raise Error('missing folder', f'usage: {con.name} set python-search <folder> [folder...]')
        names = [_path(n) for n in names]
        missing = [n for n in names if not os.path.isdir(n)]
        if missing: raise Error(f'folder not found: {missing[0]}', 'give folders that hold Python environments (each with Scripts/python.exe or bin/python)')
        d = common.read_config()                              # --add: adds to the ones already there, without repeating
        d['python_search'] = list(dict.fromkeys([*(d.get('python_search') or []), *names])) if options.get('add') else list(names)
        return common.sanitize({'file': common.write_config(d), **d})


def register_sentinel(con):
    @con.command('get', 'runs', 'the runs in a log and the state of each one: --log <file.jsonl>', aliases=('run',),
                 columns=('run', 'status', 'task', 'device', 'elapsed_s', 'problem'), fields=RUN_FIELDS, options=('log',))
    def _runs(names, options, rest):
        rs = sentinel.health(_log(options)); missing = [n for n in names if n not in {r['run'] for r in rs}]
        if missing: raise Error(f'unknown run: {missing[0]}', f'list the runs with: {con.name} get runs --log <file.jsonl>')
        return common.sanitize([r for r in rs if not names or r['run'] in names])

    @con.command('get', 'health', 'health check of the runs in a log (stalled and failed ones): --log <file.jsonl>', fields=HEALTH_FIELDS, options=('log',))
    def _health(names, options, rest):
        path = _log(options); rs = sentinel.health(path); count = {k: sum(r['status'] == k for r in rs) for k in ('ok', 'error', 'running', 'stalled', 'lost')}
        issues = [r for r in rs if r['status'] in ('error', 'stalled', 'lost')]
        return common.sanitize({'log': path, 'run_count': len(rs), **{f'{k}_count': n for k, n in count.items()}, 'healthy': not issues, 'problems': issues})   # without the user folder

    @con.command('logs', 'run', 'the events of one run (auditable JSONL): logs run <run> --log <file.jsonl> [--follow]', fields=EVENT_FIELDS, options=('log', 'follow'))
    def _logs(names, options, rest):
        import time
        path = _log(options, must_exist=not options.get('follow'))
        if not names: raise Error('missing run', 'list the runs with: get runs --log <file.jsonl>')
        if len(names) > 1:                                              # a second run is not dropped in silence
            raise Error(f'logs run takes one run, got {len(names)}: {" ".join(names)}',
                        f'read them one at a time, or see their state with: {con.name} get runs {" ".join(names)} --log <file.jsonl>')
        evs = sentinel.events(path, names[0])
        if not evs and not options.get('follow'): raise Error(f'unknown run: {names[0]}', 'list the runs with: get runs --log <file.jsonl>')
        if options.get('follow'):
            seen = 0
            while True:
                for e in evs[seen:]: print(json.dumps(common.sanitize(e)), flush=True)   # ASCII + sanitized, like the rest of the console
                seen = len(evs)
                if evs and evs[-1].get('event') in ('end', 'error'): return None
                now = sentinel.state(evs) if evs else {}                                  # this run only, from the events just read
                if now.get('status') == 'lost':
                    raise Error(f'run lost: {now["problem"]}', f'no process of the run is alive to write an end; see: {con.name} get runs --log <file.jsonl>')
                time.sleep(1); evs = sentinel.events(path, names[0])
        return common.sanitize(evs)


SMOKE_FIELDS = {'version': 'the version tested', 'fingerprint': 'the same on every computer with the same package; null when the library runs from a source folder',
                'file_count': 'files of the package with a known sha256', 'intact_file_count': 'how many of them are still as they were installed',
                'system': 'the system, its release and the machine type', 'python_version': 'the Python the test ran with', 'devices': 'the chips found, with device and name',
                'device': 'the id of a chip (gpu.0)', 'name': 'the name of a chip', 'heavy': 'whether every benchmark ran on every chip too', 'passed_count': 'checks that passed',
                'failed_count': 'checks that failed: above 0, the exit code is 1', 'skipped_count': 'checks of something this machine does not have; not a failure',
                'elapsed_s': 'the duration of the whole test', 'hint': 'what to do about a temporary folder that could not be removed; null when nothing was left',
                'checks': 'one row for each check', 'since': 'the version that brought what the check looks at', 'check': 'what must work', 'status': 'PASS, FAIL or SKIP',
                'detail': 'what was found (FAIL) or what the machine lacks (SKIP)'}


def register_smoke(con):
    """the smoke test of what is installed (ADR-0045): it runs apart, in processes of its own, and only the result comes here"""
    @con.command('run', 'smoke-test', 'checks that this installation works on this machine, whatever its chips (about a minute; no network, and nothing stays): what the '
                 'machine lacks is SKIP, and a FAIL makes the exit code 1; --heavy also runs every benchmark on every chip (minutes; run it when the chips are idle); '
                 '--file <f.json> writes the result', columns={'checks': ('status', 'since', 'check', 'detail')}, fields=SMOKE_FIELDS, options=('file', 'heavy'),
                 failed=lambda r: r['failed_count'] > 0)
    def _smoke(names, options, rest):
        from hw_ai_probe import smoke
        if names: raise Error(f'run smoke-test takes no name: {names[0]}', 'it tests the whole installation; to measure one chip: run benchmark ai <device>')
        heavy = options.get('heavy', False)
        if heavy not in (True, False): raise Error(f'--heavy takes no value: {heavy}', f'use: {con.name} run smoke-test --heavy')
        target = _file(options); config = common.config_path() if heavy and os.path.isfile(common.config_path()) else None        # a copy: the test never changes it
        def show(r, position, total): print(f'{position}/{total} {r["status"]} {r["check"]}', file=sys.stderr, flush=True)
        with _ending_on_signals():
            try: r = smoke.run(heavy=heavy, config=config, show=show)
            except smoke.NotInstalled as e: raise Error(f'no installed hw-ai-probe to test in this Python: {e}', 'install it first: pip install hw-ai-probe') from None
        if target: _write_json(target, r)
        return r
