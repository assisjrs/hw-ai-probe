"""Linux: inventário a partir de uma árvore FALSA de /proc e /sys (pasta temporária) e de uma saída falsa do lspci."""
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


def escreve(raiz, rel, texto):
    p = os.path.join(raiz, *rel.split('/')); os.makedirs(os.path.dirname(p), exist_ok=True)
    open(p, 'w', encoding='utf-8').write(texto)


def monta(tmp_path, lspci=LSPCI):
    r = str(tmp_path)
    escreve(r, 'proc/cpuinfo', CPUINFO); escreve(r, 'proc/meminfo', 'MemTotal:       16384000 kB\nMemFree: 1 kB\n')
    for card, vid, did, vram, slot in (('card0', '0x8086', '0x7d55', None, '0000:00:02.0'), ('card1', '0x10de', '0x28a0', 8589934592, '0000:01:00.0')):
        escreve(r, f'sys/class/drm/{card}/device/vendor', vid + '\n'); escreve(r, f'sys/class/drm/{card}/device/device', did + '\n')
        escreve(r, f'sys/class/drm/{card}/device/class', '0x030000\n'); escreve(r, f'sys/class/drm/{card}/device/uevent', f'DRIVER=fakedrv\nPCI_SLOT_NAME={slot}\n')
        if vram: escreve(r, f'sys/class/drm/{card}/device/mem_info_vram_total', f'{vram}\n')
    escreve(r, 'sys/class/drm/card1-HDMI-A-1/status', 'connected\n')                       # saída de vídeo não é dispositivo
    escreve(r, 'sys/class/accel/accel0/device/vendor', '0x8086\n'); escreve(r, 'sys/class/accel/accel0/device/device', '0x7d1d\n')
    escreve(r, 'sys/class/accel/accel0/device/uevent', 'DRIVER=fakevpu\nPCI_SLOT_NAME=0000:00:0b.0\n')
    escreve(r, 'sys/module/fakevpu/version', '1.2.0\n')
    escreve(r, 'sys/block/nvme0n1/size', '1953525168\n'); escreve(r, 'sys/block/nvme0n1/queue/rotational', '0\n'); escreve(r, 'sys/block/nvme0n1/device/model', 'Fake NVMe 1TB   \n')
    escreve(r, 'sys/block/sda/size', '3907029168\n'); escreve(r, 'sys/block/sda/queue/rotational', '1\n'); escreve(r, 'sys/block/sda/device/model', 'Fake HDD\n')
    escreve(r, 'sys/block/loop0/size', '100\n'); escreve(r, 'sys/block/zram0/size', '100\n')
    escreve(r, 'proc/asound/cards', ' 0 [PCH            ]: HDA-Intel - HDA Intel PCH\n                      HDA Intel PCH at 0xb1000000 irq 148\n')

    def roda(cmd, timeout=60): return lspci if cmd[0] == 'lspci' else None
    return common.Ctx(sistema='Linux', raiz=r, roda=roda, achar=lambda n: '/usr/bin/' + n if n == 'lspci' else None)


def test_cpu_instrucoes_vem_das_flags(tmp_path):
    cpu = linux.coletar(monta(tmp_path))['devices'][0]
    assert cpu['type'] == 'cpu' and cpu['name'] == 'Fake CPU X1' and cpu['vendor'] == 'FakeVendor' and cpu['model'] == 'Family 6 Model 170 Stepping 4'
    for i in ('sse', 'sse2', 'sse3', 'ssse3', 'sse4_1', 'avx', 'avx2', 'fma', 'avx512f', 'avx512_vnni', 'avx512_bf16', 'amx_tile'): assert i in cpu['instructions']
    assert 'pni' not in cpu['instructions'] and 'bf16' in cpu['precisions'] and 'int8' in cpu['precisions'] and cpu['raw']['thread_count'] == 2


def test_gpus_npu_desconhecida_memoria_audio_discos(tmp_path):
    r = linux.coletar(monta(tmp_path)); devs = r['devices']
    gpus = [d for d in devs if d['type'] == 'gpu']; assert len(gpus) == 2
    g = {d['name']: d for d in gpus}
    assert g['Fake Discrete 8G']['memory_mb'] == 8192 and g['Fake Discrete 8G']['vendor'] == 'Other Corp' and g['Fake Discrete 8G']['model'] == 'pci:10de:28a0'
    assert g['Fake iGPU']['memory_mb'] is None and g['Fake iGPU']['raw']['driver'] == 'fakedrv'
    npu = [d for d in devs if d['type'] == 'npu']
    assert len(npu) == 1 and npu[0]['identified'] is True and npu[0]['name'] == 'Fake Mystery Accel' and npu[0]['raw']['pci_class'] == 'Processing accelerators [1200]'
    assert npu[0]['driver_version'] == '1.2.0' and g['Fake iGPU']['driver_version'] is None          # a versão do módulo do driver
    assert r['memory'] == {'memory_mb': 16000, 'modules': []}
    assert r['disks'] == [{'model': 'Fake NVMe 1TB', 'size_gb': 1000.2, 'type': 'ssd', 'bus': 'nvme'},          # ordem do nome do dispositivo
                          {'model': 'Fake HDD', 'size_gb': 2000.4, 'type': 'hdd', 'bus': 'unknown'}]
    assert r['audio'] == [{'name': 'HDA Intel PCH', 'vendor': None}]


def test_sem_lspci_gpu_continua_com_ids_pci(tmp_path):
    c = monta(tmp_path); c.achar = lambda n: None; c.roda = lambda cmd, timeout=60: None
    gpus = [d for d in linux.coletar(c)['devices'] if d['type'] == 'gpu']
    assert {g['name'] for g in gpus} == {'PCI 8086:7d55', 'PCI 10de:28a0'} and all(g['identified'] for g in gpus)


def test_arvore_vazia_nao_quebra(tmp_path):
    r = linux.coletar(common.Ctx(sistema='Linux', raiz=str(tmp_path), roda=lambda c, timeout=60: None, achar=lambda n: None))
    assert r['devices'][0]['type'] == 'cpu' and r['disks'] == [] and r['audio'] == [] and r['memory']['memory_mb'] is None


def test_mapa_de_flags_e_precisoes():
    assert instructions.de_flags('fpu pni avx2 asimd'.split()) == ['sse3', 'avx2', 'neon']
    assert instructions.precisoes_cpu(['avx2']) == ['fp32', 'int8'] and instructions.precisoes_cpu([]) == ['fp32']
    assert instructions.precisoes_cpu(['amx_bf16', 'amx_int8']) == ['fp32', 'bf16', 'int8']


def test_cpu_hibrida_pelo_sysfs(tmp_path):
    """os núcleos de desempenho (cpu_core) e os eficientes (cpu_atom), contando núcleos físicos pelos irmãos (hyper-threading)"""
    r = str(tmp_path); monta(tmp_path)
    escreve(r, 'sys/devices/cpu_core/cpus', '0-3\n'); escreve(r, 'sys/devices/cpu_atom/cpus', '4-7\n')
    for c, irmaos in ((0, '0-1'), (1, '0-1'), (2, '2-3'), (3, '2-3'), (4, '4'), (5, '5'), (6, '6'), (7, '7')):
        escreve(r, f'sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list', irmaos + '\n')
    raw = linux.coletar(monta(tmp_path))['devices'][0]['raw']
    assert (raw['performance_core_count'], raw['efficient_core_count']) == (2, 4)


def test_cpu_hibrida_conta_os_nucleos_de_baixo_consumo(tmp_path):
    """na Meteor Lake os núcleos de baixo consumo ficam em cpu_lowpower; o Linux declarava 6+8 contra 6+10 do Windows"""
    r = str(tmp_path); monta(tmp_path)
    escreve(r, 'sys/devices/cpu_core/cpus', '0-1\n'); escreve(r, 'sys/devices/cpu_atom/cpus', '2-3\n'); escreve(r, 'sys/devices/cpu_lowpower/cpus', '4-5\n')
    raw = linux.coletar(monta(tmp_path))['devices'][0]['raw']
    assert (raw['performance_core_count'], raw['efficient_core_count']) == (2, 4)
