"""Linux: inventory from a FAKE /proc and /sys tree (temporary folder) and a fake lspci output."""
import os

import pytest

from hw_ai_probe import inventory
from hw_ai_probe.inventory import common, instructions, linux

CPUINFO = """processor\t: 0
model name\t: Fake CPU X1
vendor_id\t: FakeVendor
cpu family\t: 6
model\t\t: 170
stepping\t: 4
flags\t\t: fpu sse sse2 pni ssse3 sse4_1 sse4_2 avx avx2 fma avx512f avx512_vnni avx512_bf16 amx_tile

processor\t: 1
model name\t: Fake CPU X1
vendor_id\t: FakeVendor
flags\t\t: fpu sse sse2 avx avx2
"""
LSPCI = ('0000:00:02.0 "VGA compatible controller [0300]" "Fake Corp [8086]" "Fake iGPU [7d55]" -r08 "Fake Corp [8086]" "Device [0001]"\n'
         '0000:01:00.0 "3D controller [0302]" "Other Corp [10de]" "Fake Discrete 8G [28a0]" -ra1 "Other Corp [10de]" "Device [0002]"\n'
         '0000:00:0b.0 "Processing accelerators [1200]" "Fake Corp [8086]" "Fake Mystery Accel [7d1d]" -r04 "Fake Corp [8086]" "Device [0003]"\n'
         '0000:00:1f.3 "Multimedia audio controller [0401]" "Fake Corp [8086]" "Fake Audio Ctl [7e28]" -r10 "Fake Corp [8086]" "Device [0004]"\n')


def writes(root, rel, text):
    p = os.path.join(root, *rel.split('/')); os.makedirs(os.path.dirname(p), exist_ok=True)
    open(p, 'w', encoding='utf-8').write(text)


def build_fake_linux(tmp_path, lspci=LSPCI):
    r = str(tmp_path)
    writes(r, 'proc/cpuinfo', CPUINFO); writes(r, 'proc/meminfo', 'MemTotal:       16384000 kB\nMemFree: 1 kB\n')
    for card, vid, did, vram, slot in (('card0', '0x8086', '0x7d55', None, '0000:00:02.0'), ('card1', '0x10de', '0x28a0', 8589934592, '0000:01:00.0')):
        writes(r, f'sys/class/drm/{card}/device/vendor', vid + '\n'); writes(r, f'sys/class/drm/{card}/device/device', did + '\n')
        writes(r, f'sys/class/drm/{card}/device/class', '0x030000\n'); writes(r, f'sys/class/drm/{card}/device/uevent', f'DRIVER=fakedrv\nPCI_SLOT_NAME={slot}\n')
        if vram: writes(r, f'sys/class/drm/{card}/device/mem_info_vram_total', f'{vram}\n')
    writes(r, 'sys/class/drm/card1-HDMI-A-1/status', 'connected\n')                       # a video output is not a device
    writes(r, 'sys/class/accel/accel0/device/vendor', '0x8086\n'); writes(r, 'sys/class/accel/accel0/device/device', '0x7d1d\n')
    writes(r, 'sys/class/accel/accel0/device/uevent', 'DRIVER=fakevpu\nPCI_SLOT_NAME=0000:00:0b.0\n')
    writes(r, 'sys/module/fakevpu/version', '1.2.0\n')
    writes(r, 'sys/block/nvme0n1/size', '1953525168\n'); writes(r, 'sys/block/nvme0n1/queue/rotational', '0\n'); writes(r, 'sys/block/nvme0n1/device/model', 'Fake NVMe 1TB   \n')
    writes(r, 'sys/block/sda/size', '3907029168\n'); writes(r, 'sys/block/sda/queue/rotational', '1\n'); writes(r, 'sys/block/sda/device/model', 'Fake HDD\n')
    writes(r, 'sys/block/loop0/size', '100\n'); writes(r, 'sys/block/zram0/size', '100\n')
    writes(r, 'proc/asound/cards', ' 0 [PCH            ]: HDA-Intel - HDA Intel PCH\n                      HDA Intel PCH at 0xb1000000 irq 148\n')

    def run_cmd(cmd, timeout=60): return lspci if cmd[0] == 'lspci' else None
    return common.Ctx(system='Linux', root=r, run_cmd=run_cmd, find=lambda n: '/usr/bin/' + n if n == 'lspci' else None)


def test_cpu_instructions_come_from_the_flags(tmp_path):
    cpu = linux.collect(build_fake_linux(tmp_path))['devices'][0]
    assert cpu['type'] == 'cpu' and cpu['name'] == 'Fake CPU X1' and cpu['vendor'] == 'FakeVendor' and cpu['model'] == 'Family 6 Model 170 Stepping 4'
    for i in ('sse', 'sse2', 'sse3', 'ssse3', 'sse4_1', 'avx', 'avx2', 'fma', 'avx512f', 'avx512_vnni', 'avx512_bf16', 'amx_tile'): assert i in cpu['instructions']
    assert 'pni' not in cpu['instructions'] and 'bf16' in cpu['precisions'] and 'int8' in cpu['precisions'] and cpu['raw']['thread_count'] == 2


def test_gpus_unknown_npu_memory_audio_disks(tmp_path):
    r = linux.collect(build_fake_linux(tmp_path)); devs = r['devices']
    gpus = [d for d in devs if d['type'] == 'gpu']; assert len(gpus) == 2
    g = {d['name']: d for d in gpus}
    assert g['Fake Discrete 8G']['memory_mb'] == 8192 and g['Fake Discrete 8G']['vendor'] == 'Other Corp' and g['Fake Discrete 8G']['model'] == 'pci:10de:28a0'
    assert g['Fake iGPU']['memory_mb'] is None and g['Fake iGPU']['raw']['driver'] == 'fakedrv'
    npu = [d for d in devs if d['type'] == 'npu']
    assert len(npu) == 1 and npu[0]['identified'] is True and npu[0]['name'] == 'Fake Mystery Accel' and npu[0]['raw']['pci_class'] == 'Processing accelerators [1200]'
    assert npu[0]['driver_version'] == '1.2.0' and g['Fake iGPU']['driver_version'] is None          # the driver module version
    assert r['memory'] == {'memory_mb': 16000, 'modules': []}
    assert r['disks'] == [{'model': 'Fake NVMe 1TB', 'size_gb': 1000.2, 'type': 'ssd', 'bus': 'nvme'},          # order of the device name
                          {'model': 'Fake HDD', 'size_gb': 2000.4, 'type': 'hdd', 'bus': 'unknown'}]
    assert r['audio'] == [{'name': 'HDA Intel PCH', 'vendor': None}]


def test_a_gpu_on_the_root_bus_is_integrated_without_any_runtime(tmp_path):
    """the Linux collector never set shared_memory: without a runtime installed, an integrated GPU came out as dedicated, with no
    memory of its own and no declared bandwidth (Windows gets it from DXCore). A GPU straight on the root bus (no bridge above it) is
    part of the processor or chipset (ADR-0022); one behind a bridge or port is not"""
    links = {'sys/class/drm/card0/device': 'sys/devices/pci0000:00/0000:00:02.0',
             'sys/class/drm/card1/device': 'sys/devices/pci0000:00/0000:00:1c.0/0000:01:00.0',
             'sys/class/accel/accel0/device': 'sys/devices/pci0000:00/0000:00:0b.0'}
    c = build_fake_linux(tmp_path); c.resolve = links.get
    os.remove(os.path.join(str(tmp_path), 'sys', 'class', 'drm', 'card1', 'device', 'mem_info_vram_total'))   # a driver that gives no VRAM
    devs = linux.collect(c)['devices']; g = {d['name']: d for d in devs if d['type'] == 'gpu'}
    assert g['Fake iGPU']['shared_memory'] is True and g['Fake Discrete 8G']['shared_memory'] is False   # behind a bridge: not integrated
    assert not any(d['shared_memory'] for d in devs if d['type'] == 'npu')                                # the rule is the GPUs'


def test_in_a_virtual_machine_a_gpu_on_the_root_bus_is_not_called_integrated(tmp_path):
    """a cloud VM puts a passed-through dedicated card straight on its virtual root bus (00:1e.0), and that driver gives no VRAM
    through sysfs: the rule called it integrated, so its memory counted as RAM and eight cards scored as one (ADR-0022)"""
    c = build_fake_linux(tmp_path)
    writes(str(tmp_path), 'proc/cpuinfo', CPUINFO.replace('amx_tile', 'amx_tile hypervisor'))
    os.remove(os.path.join(str(tmp_path), 'sys', 'class', 'drm', 'card1', 'device', 'mem_info_vram_total'))
    c.resolve = {'sys/class/drm/card0/device': 'sys/devices/pci0000:00/0000:00:02.0',
                 'sys/class/drm/card1/device': 'sys/devices/pci0000:00/0000:00:1e.0'}.get
    assert not any(d['shared_memory'] for d in linux.collect(c)['devices'] if d['type'] == 'gpu')


def test_without_the_sysfs_links_no_gpu_is_called_integrated(tmp_path):
    """an unknown topology is not a guess: the GPU keeps shared_memory false"""
    c = build_fake_linux(tmp_path); c.resolve = lambda rel: None
    assert not any(d['shared_memory'] for d in linux.collect(c)['devices'] if d['type'] == 'gpu')


def test_the_ctx_resolves_a_sysfs_link_inside_its_root(tmp_path):
    """the real path of a link, relative to the root, with '/' (what the topology rule reads); outside the root or missing: None.
    The folder names have no ':' (the sysfs ones do): Windows refuses it in a name, and resolve does not depend on the name"""
    target = tmp_path / 'sys' / 'devices' / 'root-bus' / 'gpu'; target.mkdir(parents=True)
    c = common.Ctx(system='Linux', root=str(tmp_path), run_cmd=lambda c, timeout=60: None, find=lambda n: None)
    assert c.resolve('sys/devices/root-bus/gpu') == 'sys/devices/root-bus/gpu'
    assert c.resolve('sys/class/drm/card9/device') is None
    (tmp_path.parent / 'outside').mkdir(exist_ok=True)
    assert c.resolve('../outside') is None                                     # it exists, but leaves the root
    link = tmp_path / 'sys' / 'class' / 'drm' / 'card0'; link.mkdir(parents=True)
    try: os.symlink(str(target), str(link / 'device'))
    except (OSError, NotImplementedError): return                             # Windows without the right to create links
    assert c.resolve('sys/class/drm/card0/device') == 'sys/devices/root-bus/gpu'


def test_without_lspci_gpu_keeps_pci_ids(tmp_path):
    c = build_fake_linux(tmp_path); c.find = lambda n: None; c.run_cmd = lambda cmd, timeout=60: None
    gpus = [d for d in linux.collect(c)['devices'] if d['type'] == 'gpu']
    assert {g['name'] for g in gpus} == {'PCI 8086:7d55', 'PCI 10de:28a0'} and all(g['identified'] for g in gpus)


def test_empty_tree_does_not_break(tmp_path):
    r = linux.collect(common.Ctx(system='Linux', root=str(tmp_path), run_cmd=lambda c, timeout=60: None, find=lambda n: None))
    assert r['devices'][0]['type'] == 'cpu' and r['disks'] == [] and r['audio'] == [] and r['memory']['memory_mb'] is None


def test_flag_map_and_precisions():
    assert instructions.from_flags('fpu pni avx2 asimd'.split()) == ['sse3', 'avx2', 'neon']
    assert instructions.cpu_precisions(['avx2']) == ['fp32', 'int8'] and instructions.cpu_precisions([]) == ['fp32']
    assert instructions.cpu_precisions(['amx_bf16', 'amx_int8']) == ['fp32', 'bf16', 'int8']


def test_neon_on_a_32_bit_arm_linux():
    """a 32-bit ARM kernel writes 'neon' in /proc/cpuinfo ('asimd' is the name on 64 bits). The defect: there NEON was left out of
    the instructions, and int8 out of the precisions"""
    flags = 'half thumb fastmult vfp edsp neon vfpv3 tls vfpv4 idiva idivt vfpd32 lpae evtstrm crc32'.split()
    assert instructions.from_flags(flags) == ['neon'] and 'int8' in instructions.cpu_precisions(instructions.from_flags(flags))
    assert instructions.from_flags(['neon', 'asimd']) == ['neon']                       # both names: listed once
    assert instructions.cpu_precisions(['avx512_fp16', 'avx2']) == ['fp32', 'fp16', 'int8']   # fp16 computed natively


def test_hybrid_cpu_from_sysfs(tmp_path):
    """the performance cores (cpu_core) and the efficient ones (cpu_atom), counting physical cores by siblings (hyper-threading)"""
    r = str(tmp_path); build_fake_linux(tmp_path)
    writes(r, 'sys/devices/cpu_core/cpus', '0-3\n'); writes(r, 'sys/devices/cpu_atom/cpus', '4-7\n')
    for c, siblings in ((0, '0-1'), (1, '0-1'), (2, '2-3'), (3, '2-3'), (4, '4'), (5, '5'), (6, '6'), (7, '7')):
        writes(r, f'sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list', siblings + '\n')
    raw = linux.collect(build_fake_linux(tmp_path))['devices'][0]['raw']
    assert (raw['performance_core_count'], raw['efficient_core_count']) == (2, 4)


def test_hybrid_cpu_counts_the_low_power_cores(tmp_path):
    """on Meteor Lake the low-power cores are in cpu_lowpower; Linux declared 6+8 against Windows 6+10"""
    r = str(tmp_path); build_fake_linux(tmp_path)
    writes(r, 'sys/devices/cpu_core/cpus', '0-1\n'); writes(r, 'sys/devices/cpu_atom/cpus', '2-3\n'); writes(r, 'sys/devices/cpu_lowpower/cpus', '4-5\n')
    raw = linux.collect(build_fake_linux(tmp_path))['devices'][0]['raw']
    assert (raw['performance_core_count'], raw['efficient_core_count']) == (2, 4)


# ---------------- a server CPU in a virtual machine (measured on one: 4 vCPUs, AMX, a 504 MB L3, no cpufreq) ----------------
SERVER_FLAGS = ('fpu sse sse2 pni ssse3 fma sse4_1 sse4_2 avx f16c avx2 bmi2 hypervisor avx512f avx512_vnni avx512_bf16 avx_vnni '
                'amx_bf16 avx512_fp16 amx_tile amx_int8')


def build_fake_vm(tmp_path, name='Fake Server CPU @ 2.30GHz', mhz='2300.000', flags=SERVER_FLAGS, bogomips='4600.00'):
    """the tree of a VM: the hypervisor flag, no cpu0/cpufreq (no base_frequency), the host L3 seen whole"""
    r = str(tmp_path)
    block = f'model name\t: {name}\nvendor_id\t: FakeVendor\ncpu family\t: 6\nmodel\t\t: 173\nstepping\t: 1\ncpu MHz\t\t: {mhz}\ncpu cores\t: 4\nflags\t\t: {flags}\n'
    if bogomips: block += f'bogomips\t: {bogomips}\n'
    writes(r, 'proc/cpuinfo', '\n'.join(f'processor\t: {i}\n{block}' for i in range(4)))
    writes(r, 'proc/meminfo', 'MemTotal:       16473228 kB\n')
    for index, size in (('index0', '48K'), ('index2', '2048K'), ('index3', '516096K')):
        writes(r, f'sys/devices/system/cpu/cpu0/cache/{index}/size', size + '\n')
    return common.Ctx(system='Linux', root=r, run_cmd=lambda cmd, timeout=60: None, find=lambda n: None)


def test_a_server_cpu_in_a_vm_is_described_whole(tmp_path):
    """a VM has no cpufreq: the base clock was null, so the declared TOPS too; the CPU computes fp16 natively (avx512_fp16) and the
    precisions did not say so. The base clock comes from the '@ 2.30GHz' of the name; the huge L3 of the host is kept"""
    from hw_ai_probe import ai
    cpu = linux.collect(build_fake_vm(tmp_path))['devices'][0]
    assert cpu['raw'] == {'core_count': 4, 'thread_count': 4, 'base_clock_mhz': 2300, 'cache_mb': 504.0}
    assert cpu['precisions'] == ['fp32', 'fp16', 'bf16', 'int8']
    for i in ('amx_int8', 'amx_bf16', 'amx_tile', 'avx512_fp16', 'avx512_bf16', 'avx512_vnni', 'avx_vnni'): assert i in cpu['instructions']
    declared = ai.declared_cpu(cpu)                                         # 4 cores x 2.3 GHz x 2048 (amx_int8) and 1024 (amx_bf16) per cycle
    assert (declared['declared_int8_tops'], declared['declared_fp16_tops']) == (18.84, 9.42)


def test_a_vm_without_the_clock_in_the_name_has_the_same_base_clock_at_every_reading(tmp_path):
    """some names carry no clock, and in some VMs the 'cpu MHz' of cpuinfo is the clock of the moment: the base clock, and with it the
    declared TOPS, changed from one reading to the next. It comes from bogomips, twice the clock of the time counter, fixed since boot"""
    clocks = [linux.collect(build_fake_vm(tmp_path / mhz, name='Fake Server CPU 96-Core Processor', mhz=mhz, bogomips='4890.81'))
              ['devices'][0]['raw']['base_clock_mhz'] for mhz in ('2445.406', '3712.120', '1497.300')]
    assert clocks == [2445, 2445, 2445]


@pytest.mark.parametrize('bogomips', [None, '0.00', 'unknown'])
def test_a_vm_without_a_fixed_clock_has_no_base_clock(tmp_path, bogomips):
    """with nothing fixed to read, null: the 'cpu MHz' of the moment would give a declared TOPS that changes"""
    cpu = linux.collect(build_fake_vm(tmp_path, name='Fake Server CPU 96-Core Processor', bogomips=bogomips))['devices'][0]
    assert cpu['raw']['base_clock_mhz'] is None


def test_outside_a_vm_the_current_cpu_mhz_is_not_the_base_clock(tmp_path):
    """on a real machine 'cpu MHz' is the clock of the moment (turbo or idle): without cpufreq and without the name, null"""
    flags = SERVER_FLAGS.replace(' hypervisor', '')
    cpu = linux.collect(build_fake_vm(tmp_path, name='Fake Server CPU 96-Core Processor', mhz='3712.120', flags=flags))['devices'][0]
    assert cpu['raw']['base_clock_mhz'] is None


def test_cpufreq_base_frequency_comes_first(tmp_path):
    ctx = build_fake_vm(tmp_path)
    writes(str(tmp_path), 'sys/devices/system/cpu/cpu0/cpufreq/base_frequency', '2100000\n')
    assert linux.collect(ctx)['devices'][0]['raw']['base_clock_mhz'] == 2100


UDEV_DMI = ('S:dmi/id\nE:ID_VENDOR=Fake\nE:MEMORY_ARRAY_NUM_DEVICES=2\nE:MEMORY_DEVICE_0_SIZE=8589934592\nE:MEMORY_DEVICE_0_TYPE=DDR4\n'
            'E:MEMORY_DEVICE_0_SPEED_MTS=2133\nE:MEMORY_DEVICE_0_CONFIGURED_SPEED_MTS=1866\nE:MEMORY_DEVICE_0_LOCATOR=DIMM A\n'
            'E:MEMORY_DEVICE_1_PRESENT=0\nE:MEMORY_DEVICE_1_LOCATOR=DIMM B\n')


def test_the_memory_modules_come_from_udev_without_root(tmp_path):
    """without root there is no dmidecode, so the RAM bandwidth came out empty; systemd's udev already reads the memory devices
    of the DMI table and leaves them readable by everyone (an empty slot is PRESENT=0)"""
    ctx = build_fake_linux(tmp_path); writes(str(tmp_path), 'run/udev/data/+dmi:id', UDEV_DMI)
    assert linux.collect(ctx)['memory'] == {'memory_mb': 16000, 'modules': [{'memory_mb': 8192, 'speed_mhz': 2133, 'type': 'DDR4'}]}


def test_without_the_udev_file_the_modules_come_from_udevadm(tmp_path):
    ctx = build_fake_linux(tmp_path)
    props = '\n'.join(x[2:] for x in UDEV_DMI.splitlines() if x.startswith('E:'))
    ctx.run_cmd = lambda cmd, timeout=60: props if cmd[0] == 'udevadm' else None
    ctx.find = lambda n: '/usr/bin/udevadm' if n == 'udevadm' else None
    assert linux.collect(ctx)['memory']['modules'] == [{'memory_mb': 8192, 'speed_mhz': 2133, 'type': 'DDR4'}]


def test_the_render_node_of_a_card_comes_from_its_pci_address():
    """the first node of the system belongs to whichever card the kernel found first"""
    import types
    c = types.SimpleNamespace(list_all=lambda rel: {'sys/bus/pci/devices/0000:03:00.0/drm': ['card1', 'renderD129']}.get(rel, []))
    assert linux.render_node(c, {'raw': {'pci_slot': '0000:03:00.0'}}) == '/dev/dri/renderD129'
    assert linux.render_node(c, {'raw': {'pci_slot': '0000:00:02.0'}}) is None and linux.render_node(c, {'raw': {}}) is None and linux.render_node(c, {}) is None


# ---------------- a CPU whose /proc/cpuinfo has no 'model name' (64-bit ARM) ----------------
ARM_CORE = """processor\t: {n}
BogoMIPS\t: 48.00
Features\t: fp asimd aes crc32 atomics asimddp i8mm bf16
CPU implementer\t: 0x41
CPU architecture: 8
CPU variant\t: 0x0
CPU part\t: {part}
CPU revision\t: 0
"""


def arm_ctx(tmp_path, parts, lscpu=None, system='Linux', import_module=lambda n: None):
    writes(str(tmp_path), 'proc/cpuinfo', '\n'.join(ARM_CORE.format(n=n, part=p) for n, p in enumerate(parts)))
    writes(str(tmp_path), 'proc/meminfo', 'MemTotal:       16384000 kB\n')
    return common.Ctx(system=system, root=str(tmp_path), run_cmd=lambda cmd, timeout=60: lscpu if 'lscpu' in cmd else None, config={},
                      find=lambda n: '/usr/bin/lscpu' if n == 'lscpu' and lscpu else None, import_module=import_module)


def test_an_arm_cpu_takes_its_name_from_lscpu(tmp_path):
    """64-bit ARM has no 'model name' in /proc/cpuinfo, only the numbers of the core design: cpu.0 came out without a name. lscpu
    knows the names; a chip with several kinds of core has one 'Model name' for each"""
    text = 'Vendor ID:           ARM\nModel name:          Cortex-A55\nModel:               0\nModel name:          Cortex-A76\n'
    cpu = linux.collect(arm_ctx(tmp_path, ['0xd05', '0xd0b'], text))['devices'][0]
    assert cpu['name'] == 'Cortex-A55 + Cortex-A76' and cpu['identified'] and 'neon' in cpu['instructions'] and cpu['raw']['thread_count'] == 2


def test_an_arm_cpu_that_lscpu_does_not_know_is_named_by_its_ids(tmp_path):
    """without lscpu, or with one older than the chip (it writes '-'), the ids stand in for the name, as for a PCI card"""
    assert linux.collect(arm_ctx(tmp_path, ['0xd49', '0xd49']))['devices'][0]['name'] == 'ARM 0x41:0xd49'
    assert linux.collect(arm_ctx(tmp_path, ['0xd05', '0xd05', '0xd0b'], 'Model name:          -\n'))['devices'][0]['name'] == 'ARM 0x41:0xd05 + 0x41:0xd0b'


def test_a_cpu_that_cpuinfo_names_does_not_run_lscpu(tmp_path):
    c = build_fake_linux(tmp_path); c.find = lambda n: '/usr/bin/' + n
    c.run_cmd = lambda cmd, timeout=60: 'Model name: Other\n' if 'lscpu' in cmd else None
    assert linux.collect(c)['devices'][0]['name'] == 'Fake CPU X1'


def test_an_arm_cpu_with_a_runtime_is_listed_once(tmp_path):
    """the defect: cpu.0 without a name and cpu.1 with the name OpenVINO gives, for the only processor of the machine"""
    class Core:
        available_devices = ['CPU']
        def get_property(self, device, name): return {'FULL_DEVICE_NAME': 'ARM (0xd49)', 'OPTIMIZATION_CAPABILITIES': ['FP32', 'FP16'],
                                                      'DEVICE_TYPE': 'Type.INTEGRATED'}[name]
    openvino = type('openvino', (), {'Core': Core})
    c = arm_ctx(tmp_path, ['0xd49'], 'Model name:          Neoverse-N2\n', import_module=lambda n: openvino if n == 'openvino' else None)
    cpus = [d for d in inventory.collect(c)['devices'] if d['type'] == 'cpu']
    assert [(d['id'], d['name'], [b['name'] for b in d['backends']]) for d in cpus] == [('cpu.0', 'Neoverse-N2', ['openvino'])]


def test_android_is_read_as_the_linux_it_is(tmp_path):
    """since Python 3.13 platform.system() says 'Android' there: with no collector for that name the CPU came out as 'unknown CPU'"""
    inv = inventory.collect(arm_ctx(tmp_path, ['0xd05', '0xd0b'], system='Android'))
    assert inv['os']['system'] == 'Android' and inv['memory']['memory_mb'] == 16000
    assert [d['name'] for d in inv['devices'] if d['type'] == 'cpu'] == ['ARM 0x41:0xd05 + 0x41:0xd0b'] and inv['devices'][0]['identified']
