"""os testes de test_sentinela.py que leem a máquina de verdade (o resultado varia por máquina; só o formato e a conferência)."""
import json, subprocess, sys

import pytest

from hw_ai_probe import sentinela as s


def test_o_pid_de_verdade_vivo_e_morto():
    import os, subprocess
    assert s.processo_vivo(os.getpid()) is True
    p = subprocess.Popen([sys.executable, '-c', 'pass']); p.wait()
    assert s.processo_vivo(p.pid) is False
