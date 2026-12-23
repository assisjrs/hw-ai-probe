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
       new_device('gpu', id='gpu.1', name='Arc', vendor='Intel Corporation', shared_memory=True), new_device('npu', id='npu.0', name='NPU')]}
ALL = [f'{c}_{e}' for c in video.CODECS for e in ('nvenc', 'qsv')] + ['libx264', 'libx265', 'libsvtav1']


class FakeFfmpeg:
    def __init__(self, tmp, encoders=ALL, ssim='0.97', fails=(), other_frames=()):
        self.encoders, self.ssim, self.fails, self.other, self.calls = encoders, ssim, fails, other_frames, []

    def __call__(self, cmd, env=None, timeout=0):
        self.calls.append((cmd, env)); text = ' '.join(cmd)
        if '-encoders' in cmd: return 0, '\n'.join(f' V....D {e}  x' for e in self.encoders), ''
        if any(f in text for f in self.fails): return 1, '', '[h264 @ 0x1] No capable devices found\nmore'
        if cmd[-1].endswith('.mkv'): open(cmd[-1], 'w').close()
        if 'framemd5' in cmd: return 0, '#h\n' + '\n'.join(f'0, {i}, {i}, 1, 9, {"bad" if any(o in text for o in self.other) else i}' for i in range(video.CLIP_FRAMES)), ''
        if 'ssim' in text: return 0, '', f'[ssim @ 0x1] SSIM Y:0.9 All:{self.ssim} (17)'
        frames = int(cmd[cmd.index('-frames:v') + 1]) if '-frames:v' in cmd else 0
        return 0, '', f'bench: utime=1s stime=0s rtime={frames / 300:.3f}s'


def measure(fake, devices=None):
    r = video.measure(INV, types.SimpleNamespace(find=lambda n: 'ffmpeg', system='Windows'), devices, seconds=1, run=fake, **QUIET)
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


def test_frames_that_differ_from_the_cpu_do_not_check(tmp_path):
    r, rows = measure(FakeFfmpeg(tmp_path, other_frames=('-hwaccel cuda',)), ['gpu.0'])
    assert not r['checked'] and rows['gpu.0']['h264_decode_fps'] is None and 'differ from what the CPU decodes' in rows['gpu.0']['check']


def test_every_hardware_decoder_takes_the_frame_from_the_chip():
    """ffmpeg decodes on the CPU in silence when the chip cannot: hwdownload fails on a frame that is not on the chip"""
    for engine in (_video._nvenc({}), _video._qsv({}), _video._vaapi({})):
        for c in engine['codecs'].values(): assert c['filter'].startswith('hwdownload') and '-hwaccel_output_format' in c['decode']


def test_without_ffmpeg_it_says_what_to_install():
    with pytest.raises(Error) as e: video.measure(INV, types.SimpleNamespace(find=lambda n: None, system='Linux'), run=None)
    assert 'ffmpeg' in e.value.message and 'PATH' in e.value.hint


def test_an_engine_that_never_works_is_a_problem(tmp_path):
    r, rows = measure(FakeFfmpeg(tmp_path, fails=('nvenc', '-hwaccel cuda')), ['gpu.0'])
    assert rows['gpu.0']['problem'] and rows['gpu.0']['hint'] and not r['checked']
