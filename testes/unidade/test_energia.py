"""A fonte de energia da medida: num notebook na bateria as medidas caem 30–60%, então quem compara resultados precisa saber se a
máquina estava na tomada. Dados FALSOS aqui (o sistema de verdade fica com a integração)."""
import os

from hw_ai_probe import contrato, energia, ia


def _fonte(raiz, nome, tipo, online):
    pasta = os.path.join(raiz, 'sys', 'class', 'power_supply', nome); os.makedirs(pasta)
    open(os.path.join(pasta, 'type'), 'w').write(tipo + '\n')
    if online is not None: open(os.path.join(pasta, 'online'), 'w').write(f'{online}\n')


def test_no_windows_a_linha_de_energia_diz_tomada_ou_bateria():
    assert energia.de_status_windows(1) == 'ac' and energia.de_status_windows(0) == 'battery'
    assert energia.de_status_windows(255) is None                          # 255: o sistema não sabe


def test_no_linux_a_fonte_mains_diz_tomada_ou_bateria(tmp_path):
    r = str(tmp_path) + '/'
    assert energia.linux(r) is None                                         # sem fontes (um desktop sem a pasta): desconhecida
    _fonte(str(tmp_path), 'BAT0', 'Battery', None); _fonte(str(tmp_path), 'AC', 'Mains', 0)
    assert energia.linux(r) == 'battery'
    open(os.path.join(str(tmp_path), 'sys', 'class', 'power_supply', 'AC', 'online'), 'w').write('1\n')
    assert energia.linux(r) == 'ac'


def test_a_medida_de_ia_diz_a_fonte_de_energia():
    from test_ia import _inv, _m
    r = ia.medir(_inv(), None, ['gpu.1'], medidores={'openvino': lambda c, a, s: _m(6.0, 3.0, 47.0, [])}, declarada_de=lambda inv: [],
                 fonte_energia=lambda: 'battery')
    assert r['power_source'] == 'battery' and contrato.validar(r, 'run benchmark ai') == []


def test_no_linux_o_carregador_usb_c_tambem_e_tomada(tmp_path):
    """um notebook carregado por USB-C PD tem a fonte do tipo USB, não Mains: com ela ligada a máquina está na tomada"""
    r = str(tmp_path) + '/'
    _fonte(str(tmp_path), 'BAT0', 'Battery', None); _fonte(str(tmp_path), 'ucsi-source-psy-USBC000-001', 'USB', 1)
    assert energia.linux(r) == 'ac'


def _escopo(raiz, nome, escopo):
    open(os.path.join(raiz, 'sys', 'class', 'power_supply', nome, 'scope'), 'w').write(escopo + '\n')


def test_no_linux_os_tipos_usb_extras_contam_como_fonte_externa(tmp_path):
    r = str(tmp_path) + '/'
    _fonte(str(tmp_path), 'BAT0', 'Battery', None)
    for i, tipo in enumerate(('USB_DCP', 'USB_CDP', 'USB_ACA', 'USB_PD_PPS')):
        _fonte(str(tmp_path), f'U{i}', tipo, 1 if tipo == 'USB_PD_PPS' else 0)
    assert energia.linux(r) == 'ac'                                         # a USB_PD_PPS ligada vale: o tipo é uma fonte externa
    open(os.path.join(str(tmp_path), 'sys', 'class', 'power_supply', 'U3', 'online'), 'w').write('0\n')
    assert energia.linux(r) == 'battery'


def test_no_linux_entradas_de_periferico_com_escopo_device_sao_ignoradas(tmp_path):
    """mouse, base e controle aparecem em power_supply com scope 'Device'; a bateria e a tomada deles não dizem nada da máquina"""
    r = str(tmp_path) + '/'
    _fonte(str(tmp_path), 'BAT0', 'Battery', None); _fonte(str(tmp_path), 'AC', 'Mains', 0)
    _fonte(str(tmp_path), 'dock', 'USB', 1); _escopo(str(tmp_path), 'dock', 'Device')
    assert energia.linux(r) == 'battery'                                    # a fonte ligada da base não faz da máquina "na tomada"


def test_no_linux_sem_bateria_do_sistema_a_maquina_esta_na_tomada(tmp_path):
    """um desktop roda na rede elétrica mesmo que a fonte Mains leia 'offline'; só a bateria de periférico (Device) não conta"""
    r = str(tmp_path) + '/'
    _fonte(str(tmp_path), 'AC', 'Mains', 0)
    assert energia.linux(r) == 'ac'
    _fonte(str(tmp_path), 'mouse', 'Battery', None); _escopo(str(tmp_path), 'mouse', 'Device')
    assert energia.linux(r) == 'ac'                                         # a bateria do mouse não é a do sistema
    _fonte(str(tmp_path), 'BAT0', 'Battery', None)
    assert energia.linux(r) == 'battery'
