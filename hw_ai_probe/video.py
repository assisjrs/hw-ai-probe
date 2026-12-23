"""How fast each chip compresses and reads video (run benchmark video): ffmpeg, when it is installed, encodes and decodes a synthetic
1080p clip with the video engine of each chip, in H.264, HEVC and AV1. The encoded clip is compared with the source (SSIM), and every
decoded frame with what the CPU decodes (ADR-0029)."""
import os, re, subprocess, tempfile

from hw_ai_probe import benchmarks, chips
from hw_ai_probe.console import Error
from hw_ai_probe.inventory import common, linux
from hw_ai_probe.inventory.backends import _video

CODECS = ('h264', 'hevc', 'av1')
WIDTH, HEIGHT, RATE = 1920, 1080, 30
CLIP_FRAMES = 60                 # the source clip, kept uncompressed (187 MB) and repeated as long as the measure takes
MAX_FRAMES = 3000                # a fast engine stops here
BITRATE = '20M'                  # the same for every encoder: the speed is compared at the same size
MIN_SSIM_PCT = 90.0              # below it, what the encoder gave is not the clip
SECONDS_PER_TEST = 3.0
STEP_LIMIT_S = 180
CLIP = ('-stream_loop', '-1', '-f', 'rawvideo', '-pix_fmt', 'yuv420p', '-s', f'{WIDTH}x{HEIGHT}', '-r', str(RATE), '-i')
EMPTY = {f'{c}_{way}_fps': None for c in CODECS for way in ('encode', 'decode')}
NO_FOLDER = 'pass a folder for the test clip (about 200 MB, deleted at the end): hw-ai-probe run benchmark video --folder <folder>'
NO_FFMPEG = 'install ffmpeg (https://ffmpeg.org/download.html) and put it in the PATH'


def _run(cmd, env=None, timeout=STEP_LIMIT_S):
    """(exit code or None when it did not end in time, stdout, stderr)"""
    try:
        r = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=timeout,
                           env={**os.environ, **(env or {})})
        return r.returncode, r.stdout, r.stderr
    except subprocess.TimeoutExpired: return None, '', f'it took more than {timeout} s'
    except OSError as e: return None, '', str(e)


def _reason(err):
    """the first line of ffmpeg that says something, without the addresses it prints"""
    lines = [re.sub(r'^\[[^\]]*\]\s*', '', x).strip() for x in (err or '').splitlines() if not x.startswith('bench:')]
    return next((x for x in lines if x), 'no reason given')[:120]


def _seconds_of(err):
    """the time of the work alone, as ffmpeg -benchmark counts it (opening the program and the files stays out)"""
    m = re.search(r'\brtime=([\d.]+)s', err or ''); return float(m.group(1)) if m else None


class Ffmpeg:
    """the ffmpeg steps of the measure over one source clip"""
    def __init__(self, exe, folder, seconds, run=_run):
        self.exe, self.folder, self.seconds, self.run = exe, folder, seconds, run
        self.source, self.streams, self.hashes = os.path.join(folder, 'clip.yuv'), {}, {}

    def call(self, *args, env=None, verbose='error'):
        return self.run([self.exe, '-hide_banner', '-nostdin', '-nostats', '-v', verbose, '-y', *args], env)

    def make_source(self):
        """a moving test pattern with noise: detail that costs the encoder something, the same on every machine"""
        code, _, err = self.call('-f', 'lavfi', '-i', f'testsrc2=size={WIDTH}x{HEIGHT}:rate={RATE},noise=alls=2:allf=t:all_seed=1,format=yuv420p',
                                 '-frames:v', str(CLIP_FRAMES), '-f', 'rawvideo', self.source)
        return None if code == 0 else _reason(err)

    def timed(self, make):
        """(frames per second, the problem): a run of the clip says how many frames fill the time; make(frames) → the arguments, the env"""
        frames = CLIP_FRAMES
        for _ in range(2):
            args, env = make(frames); code, _, err = self.call('-benchmark', *args, env=env, verbose='info')
            if code != 0: return None, _reason(self.call(*args, env=env)[2] if code is not None else err)
            spent = _seconds_of(err)
            if not spent: return None, 'ffmpeg did not say how long it took'
            if spent >= self.seconds or frames >= MAX_FRAMES: break
            wanted = min(MAX_FRAMES, max(frames, int(frames * self.seconds / spent)))
            if wanted == frames: break
            frames = wanted
        return round(frames / spent, 1), None

    def prepare(self, engine, codec, encoders):
        """the stream that every chip decodes, made by the CPU so that all of them read the same one"""
        target = os.path.join(self.folder, f'{codec}-stream.mkv')
        if engine['encoder'] in encoders and self.call(*CLIP, self.source, '-frames:v', str(CLIP_FRAMES), *engine['encode'], '-b:v', BITRATE, target)[0] == 0:
            self.streams[codec] = target

    def encode(self, args, codec, env=None):
        """{'encode_fps', 'ssim_pct', 'problem'}; without a stream made by the CPU, the first encoder that passes makes it"""
        target = os.path.join(self.folder, f'{codec}.mkv')
        def make(frames): return [*CLIP, self.source, '-frames:v', str(frames), *args, '-b:v', BITRATE, target], env
        fps, problem = self.timed(make)
        if problem: return {'problem': problem}
        code, _, err = self.call('-i', target, *CLIP, self.source, '-frames:v', str(CLIP_FRAMES), '-lavfi', '[0:v]format=yuv420p[a];[a][1:v]ssim',
                                 '-f', 'null', '-', verbose='info')
        m = re.search(r'SSIM .*All:([\d.]+)', err or ''); ssim = round(float(m.group(1)) * 100, 2) if code == 0 and m else None
        ok = ssim is not None and ssim >= MIN_SSIM_PCT
        if ok and codec not in self.streams: self.streams[codec] = os.path.join(self.folder, f'{codec}-stream.mkv'); os.replace(target, self.streams[codec])
        return {'encode_fps': fps if ok else None, 'ssim_pct': ssim,
                'problem': None if ok else f'the encoded clip is not the source (SSIM {ssim}%)' if ssim is not None else 'the encoded clip could not be read back'}

    def _hash(self, codec, before=(), chain='', env=None):
        """the MD5 of every decoded frame of the clip, or the reason it could not decode"""
        code, out, err = self.call(*before, '-i', self.streams[codec], '-frames:v', str(CLIP_FRAMES), '-vf', f'{chain}format=yuv420p', '-f', 'framemd5', '-', env=env)
        frames = [x.rsplit(',', 1)[-1].strip() for x in out.splitlines() if x and not x.startswith('#')]
        return (frames, None) if code == 0 and len(frames) == CLIP_FRAMES else (None, _reason(err))

    def decode(self, before, chain, codec, env=None):
        """{'decode_fps', 'problem'} of the stream every chip reads, each frame equal to what the CPU decodes"""
        if codec not in self.hashes: self.hashes[codec] = self._hash(codec)
        reference, why = self.hashes[codec]
        if not reference: return {'problem': f'the CPU could not decode it to compare: {why}'}
        frames, problem = self._hash(codec, before, chain, env)
        if problem: return {'problem': problem}
        if frames != reference: return {'wrong': True, 'problem': 'the decoded frames differ from what the CPU decodes'}
        def make(n): return [*before, '-stream_loop', '-1', '-i', self.streams[codec], '-frames:v', str(n), '-vf', f'{chain}format=yuv420p', '-f', 'null', '-'], env
        fps, problem = self.timed(make)
        return {'decode_fps': fps, 'problem': problem}


def _place(ctx, d, system):
    """what tells ffmpeg which card this is: its render node (Linux) or its adapter number (Windows); None when the system gives none"""
    if system == 'Linux': return linux.render_node(ctx, d)
    index = (d.get('raw') or {}).get('dxgi_index')
    return None if index is None else str(index)


def _measure_chip(d, system, encoders, tool, place=None):
    engine = _video.engine(d, system, place)
    if not engine: return {'problem': 'no video engine of this device that ffmpeg can use', 'hint': None}
    if engine.get('problem'): return engine
    tests, row, notes, wrong = [], {}, [], False
    for codec in CODECS:
        c = engine['codecs'][codec]; env = engine.get('env')
        t = {'codec': codec, 'encoder': c['encoder'], 'encode_fps': None, 'decode_fps': None, 'ssim_pct': None, 'checked': False}; tests.append(t)
        if c['encoder'] in encoders: r = tool.encode(c['encode'], codec, env)
        else: r = {'problem': 'this ffmpeg was built without it'}
        t.update({k: r[k] for k in ('encode_fps', 'ssim_pct') if k in r}); wrong = wrong or r.get('ssim_pct') is not None and bool(r['problem'])
        if r['problem']: notes.append(f"{c['encoder']}: {r['problem']}")
        if c['decode'] is None: notes.append(f"{codec} decoding: not measured with {engine['backend']}")
        elif codec not in tool.streams: notes.append(f'{codec} decoding: no {codec} clip to read (no encoder made one)')
        else:
            r = tool.decode(c['decode'], c.get('filter', ''), codec, env); t['decode_fps'] = r.get('decode_fps'); wrong = wrong or bool(r.get('wrong'))
            if r['problem']: notes.append(f"{codec} decoding: {r['problem']}")
        t['checked'] = bool(t['encode_fps'] or t['decode_fps'])
        row.update({f'{codec}_encode_fps': t['encode_fps'], f'{codec}_decode_fps': t['decode_fps']})
    done = any(t['checked'] for t in tests)
    head = 'the encoded clip against the source (SSIM), the decoded frames against the CPU (MD5)'
    return {'backend': engine['backend'], **row, 'tests': tests, 'checked': done and not wrong, 'check': '; '.join([head, *notes]),
            **({} if done else {'problem': 'the video engine of this device did not work with this ffmpeg',
                                'hint': 'update the device driver and ffmpeg'})}


def measure(inv, ctx, devices=None, folder=None, seconds=SECONDS_PER_TEST, run=_run, **conditions):
    """encodes and decodes with the video engine of each chip; an NPU, which has none, only shows up when asked for by name.
    folder: where the test clip is kept during the measure, in a folder of its own that is removed at the end"""
    shown = benchmarks.given_folder(folder, NO_FOLDER)
    exe = ctx.find('ffmpeg')
    if not exe: raise Error('run benchmark video needs ffmpeg, which was not found', NO_FFMPEG)
    listed = run([exe, '-hide_banner', '-encoders'])[1]; encoders = set(re.findall(r'^\s*V\S*\s+(\S+)', listed, re.M))
    system = (inv.get('os') or {}).get('system') or ctx.system
    try: scratch = tempfile.TemporaryDirectory(prefix='hw-ai-probe-video-', dir=folder)
    except OSError as e: raise Error(f'could not use the folder {shown}: {e.strerror or e}', 'choose a folder with free space and write permission') from None
    with scratch as clips:
        tool = Ffmpeg(exe, clips, seconds, run); why = tool.make_source()
        if why: raise Error(f'ffmpeg could not make the test clip: {common.sanitize(why)}', f'the clip takes about 200 MB in {shown}; free some space or update ffmpeg')
        software = _video.engine({'type': 'cpu'}, system)['codecs']
        for codec in CODECS: tool.prepare(software[codec], codec, encoders)
        return chips.run('video', inv, lambda d: _measure_chip(d, system, encoders, tool, _place(ctx, d, system)), EMPTY, devices,
                         only=lambda d: d['type'] != 'npu' or bool(devices), **conditions)
