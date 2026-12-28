"""The video engines ffmpeg can use, by vendor: which chip each one runs on and the ffmpeg arguments of its encoders and decoders.
Not a plugin of the inventory (a leading '_'): run benchmark video reads it (hw_ai_probe/video.py, ADR-0029)."""
from hw_ai_probe.inventory.backends.cuda import _is_nvidia
from hw_ai_probe.inventory.backends.openvino import _is_intel

AMD_PCI_VENDOR = '1002'
QSV_DEVICE = 'chip'                    # the name the ffmpeg command gives the device it opens
SEVERAL = {'problem': 'the system does not say which card of ffmpeg this device is', 'hint': 'two cards here share this video engine and '
           'ffmpeg opens the first: disable the other one in the system to measure this one'}
UNPLACED = {'problem': 'the system does not say which card of ffmpeg this device is', 'hint': 'update the driver of the device, then: scan devices'}
TO_RAM = 'hwdownload,format=nv12,'     # the frame comes from the chip: a decoder that fell back to the CPU fails here instead of passing for the chip


def _is_amd(d):
    if d.get('vendor'): return 'amd' in d['vendor'].lower() or 'advanced micro' in d['vendor'].lower() or 'ati technologies' in d['vendor'].lower()
    return (d.get('model') or '').lower().startswith(f'pci:{AMD_PCI_VENDOR}:') or 'radeon' in (d.get('name') or '').lower()


def _index(d, backend):
    return next((b['index'] for b in d.get('backends') or [] if b['name'] == backend and 'index' in b), None)


def _software(d):
    return {'backend': 'software', 'codecs': {
        'h264': {'encoder': 'libx264', 'encode': ['-c:v', 'libx264', '-preset', 'medium'], 'decode': ['-c:v', 'h264']},
        'hevc': {'encoder': 'libx265', 'encode': ['-c:v', 'libx265', '-preset', 'medium', '-x265-params', 'log-level=error'], 'decode': ['-c:v', 'hevc']},
        'av1': {'encoder': 'libsvtav1', 'encode': ['-c:v', 'libsvtav1', '-preset', '8'], 'decode': ['-c:v', 'libdav1d']}}}


def _nvenc(d):
    i = str(_index(d, 'cuda') or 0); codecs = {}
    for codec in ('h264', 'hevc', 'av1'):
        codecs[codec] = {'encoder': f'{codec}_nvenc', 'encode': ['-c:v', f'{codec}_nvenc', '-gpu', i, '-preset', 'p5'],
                         'decode': ['-hwaccel', 'cuda', '-hwaccel_device', i, '-hwaccel_output_format', 'cuda'], 'filter': TO_RAM}
    return {'backend': 'nvenc', 'codecs': codecs, 'env': {'CUDA_DEVICE_ORDER': 'PCI_BUS_ID'}}   # the index is the nvidia-smi one


def _qsv(place):
    """place: the render node of the card (Linux); None opens the card the engine finds by itself (the only one of its vendor).
    The frame goes to the encoder from the RAM: uploading it in a step of its own (hwupload) failed on a card that encodes without it
    (Windows 11, driver 32.0.101.9150, ffmpeg 9.1: Could not create the texture)"""
    device = ['-init_hw_device', f'qsv={QSV_DEVICE},child_device={place}'] if place else []
    return {'backend': 'qsv', 'codecs': {codec: {
        'encoder': f'{codec}_qsv', 'encode': [*device, '-vf', 'format=nv12', '-c:v', f'{codec}_qsv', '-preset', 'medium'],
        'decode': [*device, '-hwaccel', 'qsv', *(['-hwaccel_device', QSV_DEVICE] if place else []), '-hwaccel_output_format', 'qsv', '-c:v', f'{codec}_qsv'],
        'filter': TO_RAM} for codec in ('h264', 'hevc', 'av1')}}


def _amf(d):
    return {'backend': 'amf', 'codecs': {codec: {
        'encoder': f'{codec}_amf', 'encode': ['-c:v', f'{codec}_amf', '-quality', 'balanced'], 'decode': None} for codec in ('h264', 'hevc', 'av1')}}


def _vaapi(place):
    return {'backend': 'vaapi', 'codecs': {codec: {
        'encoder': f'{codec}_vaapi', 'encode': ['-vaapi_device', place, '-vf', 'format=nv12,hwupload', '-c:v', f'{codec}_vaapi'],
        'decode': ['-hwaccel', 'vaapi', '-hwaccel_device', place, '-hwaccel_output_format', 'vaapi'], 'filter': TO_RAM}
        for codec in ('h264', 'hevc', 'av1')}}


def engine(d, system, place=None, devices=()):
    """{'backend', 'codecs': {codec: {'encoder', 'encode', 'decode' (None: not measured), 'filter'}}, 'env'} of the chip, or None.
    place: the render node of the card (Linux), for the engines that take the first card they find otherwise; devices: the devices
    of the machine. Where the card cannot be told apart from another of the same engine, the answer is {'problem', 'hint'}: another
    card would be measured in its name. On Windows the adapter number is not used: it changes with the order in which the process
    loaded the drivers (the same card was 1 in one process and 0 in another)"""
    if d['type'] == 'cpu': return _software(d)
    if d['type'] != 'gpu': return None
    def several(is_vendor): return any(x is not d and x.get('type') == 'gpu' and is_vendor(x) for x in devices)
    if _is_nvidia(d): return dict(SEVERAL) if _index(d, 'cuda') is None and several(_is_nvidia) else _nvenc(d)
    if _is_intel(d):
        if system != 'Windows': return _qsv(place) if place else dict(UNPLACED)
        return dict(SEVERAL) if several(_is_intel) else _qsv(None)
    if _is_amd(d):
        if system == 'Windows': return _amf(d)
        return _vaapi(place) if place else dict(UNPLACED)
    return None
