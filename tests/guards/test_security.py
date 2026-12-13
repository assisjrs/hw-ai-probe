"""O código de máquina do cpuid roda numa página que nunca é gravável e executável ao mesmo tempo (W^X)."""


def test_a_pagina_do_cpuid_nunca_e_gravavel_e_executavel_ao_mesmo_tempo():
    """a página não pode ser RWX (PAGE_EXECUTE_READWRITE); W^X — grava como RW, troca para só leitura e execução antes de rodar —
    evita alarme de antivírus e políticas corporativas"""
    import inspect
    from hw_ai_probe.inventory import instructions
    fonte = inspect.getsource(instructions._executar)
    assert '0x40' not in fonte and 'VirtualProtect' in fonte and '0x20' in fonte   # PAGE_EXECUTE_READ
