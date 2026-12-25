"""run benchmark video with a fake ffmpeg: what counts as the chip, what fails and what is only absent."""
import types

import pytest

from chip_fakes import QUIET
from hw_ai_probe import contract, video
from hw_ai_probe.console import Error
from hw_ai_probe.inventory.backends import _video
from hw_ai_probe.inventory.common import new_device

INV = {'os': {'system': 'Windows'}, 'devices': [new_device('cpu', id='cpu.0', name='CPU'),
       new_device('gpu', id='gpu.0', name='Card', vendor='NVIDIA', memory_mb=8188, backends=[{'name': 'cuda', 'index': 1}]),
       new_device('gpu', id='gpu.1', name='Arc', vendor='Intel Corporation', shared_memory=True, raw={'dxgi_index': 0}), new_device('npu', id='npu.0', name='NPU')]}
ALL = [f'{c}_{e}' for c in video.CODECS for e in ('nvenc', 'qsv')] + ['libx264', 'libx265', 'libsvtav1']


class FakeFfmpeg:
    def __init__(self, tmp, encoders=ALL, ssim='0.97', fails=(), other_frames=()):
        self.folder, self.encoders, self.ssim, self.fails, self.other, self.calls = str(tmp), encoders, ssim, fails, other_frames, []

    def __call__(self, cmd, env=None, timeout=0):
        self.calls.append((cmd, env)); text = ' '.join(cmd)
        if '-encoders' in cmd: return 0, '\n'.join(f' V....D {e}  x' for e in self.encoders), ''
        if any(f in text for f in self.fails): return 1, '', '[h264 @ 0x1] No capable devices found\nmore'
        if cmd[-1].endswith('.mkv'): open(cmd[-1], 'w').close()
        if 'framemd5' in cmd: return 0, '#h\n' + '\n'.join(f'0, {i}, {i}, 1, 9, {"bad" if any(o in text for o in self.other) else i}' for i in range(video.CLIP_FRAMES)), ''
        if 'ssim' in text: return 0, '', f'[ssim @ 0x1] SSIM Y:0.9 All:{self.ssim} (17)'
        frames = int(cmd[cmd.index('-frames:v') + 1]) if '-frames:v' in cmd else 0
        return 0, '', f'bench: utime=1s stime=0s rtime={frames / 300:.3f}s'


def ctx(system='Windows', nodes=None):
    return types.SimpleNamespace(find=lambda n: 'ffmpeg', system=system, list_all=lambda rel: (nodes or {}).get(rel, []))


def measure(fake, devices=None, inv=INV, nodes=None):
    r = video.measure(inv, ctx(inv['os']['system'], nodes), devices, folder=fake.folder, seconds=1, run=fake, **QUIET)
    assert contract.validate(r, 'run benchmark video') == []
    return r, {d['device']: d for d in r['devices']}


def test_each_chip_with_its_own_engine(tmp_path):
    r, rows = measure(FakeFfmpeg(tmp_path))
    assert {k: v['backend'] for k, v in rows.items()} == {'cpu.0': 'software', 'gpu.0': 'nvenc', 'gpu.1': 'qsv'}      # the NPU has none
    assert r['checked'] and rows['gpu.0']['h264_encode_fps'] == pytest.approx(300, rel=0.01) and rows['gpu.0']['av1_decode_fps']


def test_the_card_is_the_one_of_the_inventory(tmp_path):
    """without the PCI order, card 1 of nvidia-smi can be card 0 of the encoder: the wrong chip would be measured"""
    fake = FakeFfmpeg(tmp_path); measure(fake, ['gpu.0'])
    encode = next((c, e) for c, e in fake.calls if 'h264_nvenc' in c)
    assert encode[0][encode[0].index('-gpu') + 1] == '1' and encode[1] == {'CUDA_DEVICE_ORDER': 'PCI_BUS_ID'}


def test_a_codec_the_chip_does_not_have_is_null_and_does_not_fail_the_rest(tmp_path):
    r, rows = measure(FakeFfmpeg(tmp_path, fails=('av1_nvenc',)), ['gpu.0'])
    assert rows['gpu.0']['av1_encode_fps'] is None and rows['gpu.0']['checked'] and 'av1_nvenc: No capable devices found' in rows['gpu.0']['check']


def test_a_clip_that_is_not_the_source_does_not_check(tmp_path):
    r, rows = measure(FakeFfmpeg(tmp_path, ssim='0.41'), ['gpu.0'])
    assert not r['checked'] and rows['gpu.0']['h264_encode_fps'] is None and 'SSIM 41.0%' in rows['gpu.0']['check']


def test_a_ruined_clip_is_not_the_one_the_chips_read(tmp_path):
    """without a software encoder, the clip to decode comes from the first chip that encodes it well: never from one that ruined it"""
    r, rows = measure(FakeFfmpeg(tmp_path, encoders=['h264_nvenc'], ssim='0.41'), ['gpu.0'])
    assert rows['gpu.0']['h264_decode_fps'] is None and 'no h264 clip to read' in rows['gpu.0']['check']


def test_frames_that_differ_from_the_cpu_do_not_check(tmp_path):
    r, rows = measure(FakeFfmpeg(tmp_path, other_frames=('-hwaccel cuda',)), ['gpu.0'])
    assert not r['checked'] and rows['gpu.0']['h264_decode_fps'] is None and 'differ from what the CPU decodes' in rows['gpu.0']['check']


def test_every_hardware_decoder_takes_the_frame_from_the_chip():
    """ffmpeg decodes on the CPU in silence when the chip cannot: hwdownload fails on a frame that is not on the chip"""
    for engine in (_video._nvenc({}), _video._qsv(None), _video._qsv('/dev/dri/renderD129'), _video._vaapi('/dev/dri/renderD129')):
        for c in engine['codecs'].values(): assert c['filter'].startswith('hwdownload') and '-hwaccel_output_format' in c['decode']


def test_without_ffmpeg_it_says_what_to_install(tmp_path):
    with pytest.raises(Error) as e: video.measure(INV, types.SimpleNamespace(find=lambda n: None, system='Linux'), folder=str(tmp_path), run=None)
    assert 'ffmpeg' in e.value.message and 'PATH' in e.value.hint


def test_an_engine_that_never_works_is_a_problem(tmp_path):
    r, rows = measure(FakeFfmpeg(tmp_path, fails=('nvenc', '-hwaccel cuda')), ['gpu.0'])
    assert rows['gpu.0']['problem'] and rows['gpu.0']['hint'] and not r['checked']


# ---------------- where it writes ----------------
def test_it_writes_only_inside_the_folder_given_and_leaves_nothing(tmp_path):
    """the clip takes about 190 MB: written to the temporary folder of the system, it would fill a disk nobody chose"""
    fake = FakeFfmpeg(tmp_path / 'new' / 'scratch'); measure(fake, ['cpu.0'])
    written = [a for c, _ in fake.calls for a in c if a.endswith(('.mkv', '.yuv'))]
    assert written and all(a.startswith(fake.folder) for a in written)
    assert (tmp_path / 'new' / 'scratch').is_dir() and not list((tmp_path / 'new' / 'scratch').iterdir())   # the folder stays, as with --file; the clip does not


def test_without_a_folder_nothing_is_written(tmp_path, monkeypatch):
    fake = FakeFfmpeg(tmp_path); monkeypatch.setattr(video.tempfile, 'tempdir', str(tmp_path / 'system'))
    for folder in (None, ''):
        with pytest.raises(Error) as e: video.measure(INV, ctx(), folder=folder, run=fake)
        assert e.value.message == 'missing --folder' and 'run benchmark video --folder' in e.value.hint
    assert fake.calls == [] and not (tmp_path / 'system').exists()


def test_a_folder_that_is_a_file_is_refused(tmp_path):
    (tmp_path / 'f').write_text('x'); fake = FakeFfmpeg(tmp_path / 'f')
    with pytest.raises(Error) as e: measure(fake)
    assert e.value.message.startswith('not a folder') and fake.calls == []


# ---------------- which card of two ----------------
def _intel(i, **raw): return new_device('gpu', id=f'gpu.{i}', name=f'Intel {i}', vendor='Intel Corporation', raw=raw)


def _device_args(fake, encoder, flag):
    """the value of 'flag' in the encode and in the decode calls of this encoder's codec"""
    codec = encoder.split('_')[0]
    cmds = [c for c, _ in fake.calls if encoder in c and ('-b:v' in c or 'framemd5' in c or '-stream_loop' in c and f'{codec}-stream.mkv' in ' '.join(c))]
    assert len(cmds) >= 2 and all(flag in c for c in cmds), cmds
    return {c[c.index(flag) + 1] for c in cmds}


def test_two_cards_of_one_vendor_on_linux_are_each_measured_on_its_own_node(tmp_path):
    """with a fixed /dev/dri/renderD128, the second card would get the numbers of the first"""
    inv = {'os': {'system': 'Linux'}, 'devices': [_intel(0, pci_slot='0000:03:00.0'), _intel(1, pci_slot='0000:00:02.0')]}
    nodes = {'sys/bus/pci/devices/0000:03:00.0/drm': ['card1', 'renderD129'], 'sys/bus/pci/devices/0000:00:02.0/drm': ['card0', 'renderD128']}
    for device, node in (('gpu.0', 'renderD129'), ('gpu.1', 'renderD128')):
        fake = FakeFfmpeg(tmp_path); r, rows = measure(fake, [device], inv, nodes)
        assert rows[device]['backend'] == 'qsv' and rows[device]['checked']
        assert _device_args(fake, 'h264_qsv', '-init_hw_device') == {f'qsv=chip,child_device=/dev/dri/{node}'}


def test_the_only_card_of_its_engine_on_windows_is_opened_without_an_adapter_number(tmp_path):
    """the adapter number changes with the order the process loaded the drivers: number 1 of the inventory was number 0 for ffmpeg, and
    the engine did not open (MFX session: -9). Alone, the engine finds its card"""
    fake = FakeFfmpeg(tmp_path); r, rows = measure(fake, ['gpu.1'])          # INV: one card of this engine, beside one of another
    assert rows['gpu.1']['backend'] == 'qsv' and rows['gpu.1']['checked']
    assert not any(a.startswith(('-init_hw_device', 'qsv=')) or 'child_device' in a for c, _ in fake.calls for a in c)


def test_two_cards_of_one_engine_on_windows_are_not_measured_one_as_the_other(tmp_path):
    inv = {'os': {'system': 'Windows'}, 'devices': [_intel(0, dxgi_index=2), _intel(1, dxgi_index=0)]}
    fake = FakeFfmpeg(tmp_path); r, rows = measure(fake, None, inv)
    assert all(rows[d]['backend'] is None and 'which card' in rows[d]['problem'] and 'two' in rows[d]['hint'] for d in ('gpu.0', 'gpu.1'))
    of_the_engine = {'qsv', *(f'{c}_qsv' for c in video.CODECS)}              # whole arguments: the random name of the folder may have these letters
    assert not any(of_the_engine & set(c) for c, _ in fake.calls)


def test_the_frame_goes_to_the_encoder_from_the_ram(tmp_path):
    """sending the frame to the chip in a step of its own (hwupload) failed on the card that encodes without it (Could not create the texture)"""
    for system, inv, nodes in (('Windows', INV, None), ('Linux', {'os': {'system': 'Linux'}, 'devices': [_intel(0, pci_slot='0000:00:02.0')]},
                                                         {'sys/bus/pci/devices/0000:00:02.0/drm': ['renderD128']})):
        fake = FakeFfmpeg(tmp_path); measure(fake, None, inv, nodes)
        encodes = [c for c, _ in fake.calls if 'h264_qsv' in c and '-b:v' in c]
        assert encodes and not any('hwupload' in a for c in encodes for a in c), system


def test_vaapi_uses_the_node_of_the_card(tmp_path):
    inv = {'os': {'system': 'Linux'}, 'devices': [new_device('gpu', id='gpu.0', name='Radeon', vendor='Advanced Micro Devices', raw={'pci_slot': '0000:07:00.0'})]}
    fake = FakeFfmpeg(tmp_path, encoders=[f'{c}_vaapi' for c in video.CODECS]); r, rows = measure(fake, None, inv, {'sys/bus/pci/devices/0000:07:00.0/drm': ['renderD130']})
    assert rows['gpu.0']['backend'] == 'vaapi' and not any('renderD128' in a for c, _ in fake.calls for a in c)
    assert any('/dev/dri/renderD130' in c for c, _ in fake.calls)


def test_a_card_the_system_does_not_place_is_not_measured_as_another(tmp_path):
    """Linux, no PCI address or no render node: ffmpeg would take the first card it finds"""
    inv = {'os': {'system': 'Linux'}, 'devices': [_intel(0)]}
    fake = FakeFfmpeg(tmp_path); r, rows = measure(fake, None, inv)
    assert rows['gpu.0']['backend'] is None and 'which card' in rows['gpu.0']['problem'] and rows['gpu.0']['hint']
    of_the_engine = {'qsv', *(f'{c}_qsv' for c in video.CODECS)}              # whole arguments: the random name of the folder may have these letters
    assert not any(of_the_engine & set(c) for c, _ in fake.calls)
