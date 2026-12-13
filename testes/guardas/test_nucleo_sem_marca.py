"""O núcleo da lib não fala em marca: só os plugins (backends/) conhecem fabricantes."""
import json, os, re

from hw_ai_probe import inventario
from hw_ai_probe.inventario import comum, windows
from test_inv_windows import PS, registro_falso

RAIZ = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'hw_ai_probe')


def test_o_nucleo_nao_tem_marca_so_os_plugins():
    marcas = re.compile(r'\b(rtx|arc|nvidia)\b', re.I)
    achados = []
    for d, _, fs in os.walk(RAIZ):
        if os.sep + 'backends' in d + os.sep and d.endswith('backends'): continue
        for f in fs:
            if f.endswith('.py') and marcas.search(open(os.path.join(d, f), encoding='utf-8').read()): achados.append(os.path.join(d, f))
    assert not achados, achados
