"""The video benchmark on the real CPU with the real ffmpeg, when there is one: the format and the self-checks. The benchmarks that
open an AI runtime are left out here, as run benchmark ai is: they warm the chips."""
import shutil

import pytest

from hw_ai_probe import contract, video
from hw_ai_probe.inventory import common


@pytest.mark.skipif(not shutil.which('ffmpeg'), reason='no ffmpeg on this machine')
def test_video_on_the_cpu(monkeypatch, tmp_path):
    monkeypatch.setattr(video, 'CODECS', ('h264',))                            # one codec: the slow ones add nothing to the check
    inv = {'os': {}, 'devices': [common.new_device('cpu', id='cpu.0', name='CPU')]}
    r = video.measure(inv, common.Ctx(), folder=str(tmp_path), seconds=0.1); row = r['devices'][0]
    assert contract.validate(r, 'run benchmark video') == []
    if not r['tests'][0]['ssim_pct']: pytest.skip(f"this ffmpeg has no H.264 encoder: {row['check']}")
    assert r['checked'] and row['h264_encode_fps'] > 0 and row['h264_decode_fps'] > 0, row['check']
    assert not list(tmp_path.iterdir())                                        # the clip is gone
