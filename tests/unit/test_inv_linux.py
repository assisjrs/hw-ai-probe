"""Linux: inventory from a FAKE /proc and /sys tree (temporary folder) and a fake lspci output."""
import os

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
